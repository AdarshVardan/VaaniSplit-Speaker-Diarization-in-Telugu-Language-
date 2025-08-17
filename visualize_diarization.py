import os
import numpy as np
import torch
import yaml
import torchaudio
import pandas as pd
import concurrent.futures
import time
import glob
import hashlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import LineCollection
from matplotlib.ticker import FuncFormatter
from pyannote.audio import Pipeline
from pyannote.audio.pipelines import SpeakerDiarization
from pyannote.audio import Model
from pyannote.audio.tasks import SpeakerDiarization as SpeakerDiarizationTask
from pyannote.core import Segment, Timeline, Annotation
from pyannote.metrics.diarization import DiarizationErrorRate
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import librosa
import json
import re
from pyannote.database import Protocol
from pyannote.database.protocol import SpeakerDiarizationProtocol
from datetime import datetime
from functools import partial
from scipy.signal import butter, filtfilt
import soundfile as sf

def visualize_diarization(diarization_result, output_file=None, show_plot=False, title=None):
    """
    Create a visualization of the diarization result
    
    Args:
        diarization_result: List of diarization segments
        output_file: Path to save visualization
        show_plot: Whether to display the plot
        title: Plot title
        
    Returns:
        Figure: Matplotlib figure object
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.colors import LinearSegmentedColormap
    
    # Check if result is empty
    if not diarization_result:
        print("Warning: Empty diarization result. Creating empty visualization.")
        fig, ax = plt.subplots(figsize=(10, 2))
        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Speaker')
        ax.set_title(title or 'Speaker Diarization Result (Empty)')
        return fig
    
    # Get unique speakers
    speakers = sorted(set(segment['speaker'] for segment in diarization_result))
    num_speakers = len(speakers)
    
    # Create custom colormap for better distinction between speakers
    if num_speakers <= 10:
        speaker_colors = plt.cm.get_cmap('tab10', num_speakers)
    else:
        # Create a custom colormap with more distinct colors
        import colorsys
        
        colors = []
        for i in range(num_speakers):
            hue = i / num_speakers
            # Higher saturation and value for better visibility
            rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
            colors.append(rgb)
        
        speaker_colors = LinearSegmentedColormap.from_list('custom_cmap', colors, N=num_speakers)
    
    # Create figure with dynamic height based on number of speakers
    height = max(4, min(10, 1 + num_speakers * 0.5))
    fig, ax = plt.subplots(figsize=(12, height))
    
    # Calculate audio duration from last segment
    audio_duration = max(segment['end'] for segment in diarization_result)
    
    # Create barcode-style visualization
    speaker_y_positions = {speaker: i for i, speaker in enumerate(speakers)}
    
    # Plot each segment
    for i, segment in enumerate(diarization_result):
        speaker = segment['speaker']
        speaker_idx = speakers.index(speaker)
        y_pos = speaker_y_positions[speaker]
        
        # Add segment rectangle
        rect = patches.Rectangle(
            (segment['start'], y_pos - 0.4),
            segment['duration'],
            0.8,
            linewidth=1,
            edgecolor='black',
            facecolor=speaker_colors(speaker_idx),
            alpha=0.7
        )
        ax.add_patch(rect)
        
        # Add time labels for longer segments
        if segment['duration'] > audio_duration * 0.05:  # Only label segments >5% of total duration
            ax.text(
                segment['start'] + segment['duration']/2,
                y_pos,
                f"{segment['duration']:.1f}s",
                horizontalalignment='center',
                verticalalignment='center',
                fontsize=8,
                color='black'
            )
    
    # Format the plot
    ax.set_xlim(0, audio_duration)
    ax.set_ylim(-0.5, num_speakers - 0.5)
    ax.set_xlabel('Time (seconds)')
    ax.set_yticks(range(num_speakers))
    ax.set_yticklabels(speakers)
    
    # Add gridlines for readability
    ax.grid(True, axis='x', linestyle='--', alpha=0.3)
    
    # Add timeline markers
    marker_interval = max(1, int(audio_duration / 20))  # Aim for ~20 markers
    for t in range(0, int(audio_duration) + 1, marker_interval):
        ax.axvline(x=t, color='gray', linestyle='--', alpha=0.3)
        
        # Add formatted time labels (MM:SS)
        minutes = t // 60
        seconds = t % 60
        ax.text(t, -0.5, f"{minutes:02d}:{seconds:02d}", 
                horizontalalignment='center', verticalalignment='top', fontsize=8)
    
    # Add title
    if title:
        ax.set_title(title)
    else:
        ax.set_title(f'Speaker Diarization Result - {len(speakers)} speakers, {audio_duration:.1f}s')
    
    # Add legend
    handles = [patches.Patch(color=speaker_colors(i), label=speaker) 
               for i, speaker in enumerate(speakers)]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.05), 
              ncol=min(5, len(speakers)))
    
    plt.tight_layout()
    
    # Save if output file specified
    if output_file:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {output_file}")
    
    # Show plot if requested
    if show_plot:
        plt.show()
    else:
        plt.close()
    
    return fig

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import colorsys
import io
import soundfile as sf
from pyannote.core import Segment
from sklearn.decomposition import PCA
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("UMAP not available. Install with: pip install umap-learn")

def visualize_diarization_emb(diarization_result, output_file=None, show_plot=False, title=None):
    """
    Create a visualization of the diarization result
    
    Args:
        diarization_result: List of diarization segments
        output_file: Path to save visualization
        show_plot: Whether to display the plot
        title: Plot title
        
    Returns:
        Figure: Matplotlib figure object
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.colors import LinearSegmentedColormap
    
    # Check if result is empty
    if not diarization_result:
        print("Warning: Empty diarization result. Creating empty visualization.")
        fig, ax = plt.subplots(figsize=(10, 2))
        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Speaker')
        ax.set_title(title or 'Speaker Diarization Result (Empty)')
        return fig
    
    # Get unique speakers
    speakers = sorted(set(segment['speaker'] for segment in diarization_result))
    num_speakers = len(speakers)
    
    # Create custom colormap for better distinction between speakers
    if num_speakers <= 10:
        speaker_colors = plt.cm.get_cmap('tab10', num_speakers)
    else:
        # Create a custom colormap with more distinct colors
        import colorsys
        
        colors = []
        for i in range(num_speakers):
            hue = i / num_speakers
            # Higher saturation and value for better visibility
            rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
            colors.append(rgb)
        
        speaker_colors = LinearSegmentedColormap.from_list('custom_cmap', colors, N=num_speakers)
    
    # Create figure with dynamic height based on number of speakers
    height = max(4, min(10, 1 + num_speakers * 0.5))
    fig, ax = plt.subplots(figsize=(12, height))
    
    # Calculate audio duration from last segment
    audio_duration = max(segment['end'] for segment in diarization_result)
    
    # Create barcode-style visualization
    speaker_y_positions = {speaker: i for i, speaker in enumerate(speakers)}
    
    # Plot each segment
    for i, segment in enumerate(diarization_result):
        speaker = segment['speaker']
        speaker_idx = speakers.index(speaker)
        y_pos = speaker_y_positions[speaker]
        
        # Add segment rectangle
        rect = patches.Rectangle(
            (segment['start'], y_pos - 0.4),
            segment['duration'],
            0.8,
            linewidth=1,
            edgecolor='black',
            facecolor=speaker_colors(speaker_idx),
            alpha=0.7
        )
        ax.add_patch(rect)
        
        # Add time labels for longer segments
        if segment['duration'] > audio_duration * 0.05:  # Only label segments >5% of total duration
            ax.text(
                segment['start'] + segment['duration']/2,
                y_pos,
                f"{segment['duration']:.1f}s",
                horizontalalignment='center',
                verticalalignment='center',
                fontsize=8,
                color='black'
            )
    
    # Format the plot
    ax.set_xlim(0, audio_duration)
    ax.set_ylim(-0.5, num_speakers - 0.5)
    ax.set_xlabel('Time (seconds)')
    ax.set_yticks(range(num_speakers))
    ax.set_yticklabels(speakers)
    
    # Add gridlines for readability
    ax.grid(True, axis='x', linestyle='--', alpha=0.3)
    
    # Add timeline markers
    marker_interval = max(1, int(audio_duration / 20))  # Aim for ~20 markers
    for t in range(0, int(audio_duration) + 1, marker_interval):
        ax.axvline(x=t, color='gray', linestyle='--', alpha=0.3)
        
        # Add formatted time labels (MM:SS)
        minutes = t // 60
        seconds = t % 60
        ax.text(t, -0.5, f"{minutes:02d}:{seconds:02d}", 
                horizontalalignment='center', verticalalignment='top', fontsize=8)
    
    # Add title
    if title:
        ax.set_title(title)
    else:
        ax.set_title(f'Speaker Diarization Result - {len(speakers)} speakers, {audio_duration:.1f}s')
    
    # Add legend
    handles = [patches.Patch(color=speaker_colors(i), label=speaker) 
               for i, speaker in enumerate(speakers)]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.05), 
              ncol=min(5, len(speakers)))
    
    plt.tight_layout()
    
    # Save if output file specified
    if output_file:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {output_file}")
    
    # Show plot if requested
    if show_plot:
        plt.show()
    else:
        plt.close()
    
    return fig


def extract_speaker_embeddings(pipeline, audio_path):
    """
    Extract speaker embeddings from an audio file for visualization
    
    Args:
        pipeline: Diarization pipeline
        audio_path: Path to audio file
        
    Returns:
        tuple: (embeddings, labels)
    """
    try:
        # Check if pipeline has embedding
        if not hasattr(pipeline, 'embedding') or pipeline.embedding is None:
            print("Warning: Pipeline does not have an embedding model")
            return np.array([]), np.array([])
        
        # Apply diarization to get segments
        diarization = pipeline(audio_path)
        
        # Extract embeddings for each segment
        embeddings = []
        labels = []
        
        # Load the audio file once
        import soundfile as sf
        try:
            audio, sample_rate = sf.read(audio_path)
        except Exception as e:
            print(f"Error loading audio file: {e}")
            return np.array([]), np.array([])
        
        for segment, track, speaker in diarization.itertracks(yield_label=True):
            try:
                # Get segment boundaries
                start, end = segment.start, segment.end
                duration = end - start
                
                # Skip very short segments
                if duration < 0.5:
                    continue
                
                # Create a segment for embedding extraction
                seg = Segment(start, end)
                
                # Use the pipeline's embedding model correctly
                # Create the waveform segment from the loaded audio
                start_sample = int(start * sample_rate)
                end_sample = min(int(end * sample_rate), len(audio))
                
                if start_sample >= end_sample:
                    continue
                
                # Extract the audio segment
                audio_segment = audio[start_sample:end_sample]
                if len(audio_segment.shape) > 1:  # If stereo, take the first channel
                    audio_segment = audio_segment[:, 0]
                
                # Create temporary file for the segment
                import tempfile
                import os
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                    temp_path = temp_file.name
                
                # Save segment to temporary file
                sf.write(temp_path, audio_segment, sample_rate)
                
                try:
                    # Extract embedding using the proper method
                    emb = pipeline.embedding(temp_path)
                    
                    if emb is not None:
                        embeddings.append(emb)
                        labels.append(speaker)
                finally:
                    # Clean up the temporary file
                    try:
                        os.unlink(temp_path)
                    except:
                        pass
                    
            except Exception as e:
                print(f"Error extracting embedding for segment {segment}: {e}")
                continue
        
        # Convert to numpy arrays
        if embeddings:
            # Stack embeddings if there are multiple
            embeddings = np.vstack(embeddings)
            labels = np.array(labels)
            return embeddings, labels
        else:
            return np.array([]), np.array([])
            
    except Exception as e:
        print(f"Error extracting embeddings: {e}")
        return np.array([]), np.array([])


def visualize_embeddings_umap(embeddings, labels, output_file=None, show_plot=False, title=None, n_neighbors=15, min_dist=0.1):
    """
    Visualize speaker embeddings using UMAP dimensionality reduction
    
    Args:
        embeddings: Speaker embeddings matrix (n_samples, n_features)
        labels: Speaker labels
        output_file: Path to save visualization
        show_plot: Whether to display the plot
        title: Plot title
        n_neighbors: UMAP n_neighbors parameter
        min_dist: UMAP min_dist parameter
        
    Returns:
        Figure: Matplotlib figure object
    """
    if not UMAP_AVAILABLE:
        print("UMAP not available. Install with: pip install umap-learn")
        # Fall back to PCA
        return visualize_embeddings_pca(embeddings, labels, output_file, show_plot, title)
    
    # Check if we have embeddings
    if embeddings.size == 0 or labels.size == 0:
        print("Warning: No embeddings to visualize")
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.text(0.5, 0.5, "No embeddings available", 
                horizontalalignment='center', verticalalignment='center')
        if output_file:
            plt.savefig(output_file, dpi=300)
        if show_plot:
            plt.show()
        else:
            plt.close()
        return fig
    
    # Reduce dimensionality with UMAP
    print("Applying UMAP dimensionality reduction...")
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
    
    try:
        # Apply UMAP reduction
        reduced_embeddings = reducer.fit_transform(embeddings)
        
        # Create scatter plot
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Get unique labels
        unique_labels = np.unique(labels)
        
        # Create colormap
        cmap = plt.cm.get_cmap('tab10', len(unique_labels))
        
        # Plot each speaker
        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax.scatter(
                reduced_embeddings[mask, 0],
                reduced_embeddings[mask, 1],
                c=[cmap(i)],
                label=label,
                alpha=0.7,
                s=100,
                edgecolors='k'
            )
        
        # Add labels and title
        ax.set_xlabel('UMAP Dimension 1')
        ax.set_ylabel('UMAP Dimension 2')
        ax.set_title(title or 'Speaker Embeddings (UMAP)')
        
        # Add legend
        ax.legend(title='Speaker', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Tight layout
        plt.tight_layout()
        
        # Save if output file specified
        if output_file:
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"UMAP visualization saved to {output_file}")
        
        # Show plot if requested
        if show_plot:
            plt.show()
        else:
            plt.close()
        
        return fig
        
    except Exception as e:
        print(f"Error during UMAP reduction: {e}")
        # Fall back to PCA
        return visualize_embeddings_pca(embeddings, labels, output_file, show_plot, title)


def visualize_embeddings_pca(embeddings, labels, output_file=None, show_plot=False, title=None):
    """
    Visualize speaker embeddings using PCA dimensionality reduction (fallback when UMAP is not available)
    
    Args:
        embeddings: Speaker embeddings matrix (n_samples, n_features)
        labels: Speaker labels
        output_file: Path to save visualization
        show_plot: Whether to display the plot
        title: Plot title
        
    Returns:
        Figure: Matplotlib figure object
    """
    # Check if we have embeddings
    if embeddings.size == 0 or labels.size == 0:
        print("Warning: No embeddings to visualize")
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.text(0.5, 0.5, "No embeddings available", 
                horizontalalignment='center', verticalalignment='center')
        if output_file:
            plt.savefig(output_file, dpi=300)
        if show_plot:
            plt.show()
        else:
            plt.close()
        return fig
    
    # Reduce dimensionality with PCA
    print("Applying PCA dimensionality reduction...")
    pca = PCA(n_components=2, random_state=42)
    
    try:
        # Apply PCA reduction
        reduced_embeddings = pca.fit_transform(embeddings)
        
        # Create scatter plot
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Get unique labels
        unique_labels = np.unique(labels)
        
        # Create colormap
        cmap = plt.cm.get_cmap('tab10', len(unique_labels))
        
        # Plot each speaker
        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax.scatter(
                reduced_embeddings[mask, 0],
                reduced_embeddings[mask, 1],
                c=[cmap(i)],
                label=label,
                alpha=0.7,
                s=100,
                edgecolors='k'
            )
        
        # Add labels and title
        ax.set_xlabel('PCA Dimension 1')
        ax.set_ylabel('PCA Dimension 2')
        ax.set_title(title or 'Speaker Embeddings (PCA)')
        
        # Add legend
        ax.legend(title='Speaker', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Tight layout
        plt.tight_layout()
        
        # Save if output file specified
        if output_file:
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"PCA visualization saved to {output_file}")
        
        # Show plot if requested
        if show_plot:
            plt.show()
        else:
            plt.close()
        
        return fig
        
    except Exception as e:
        print(f"Error during PCA reduction: {e}")
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.text(0.5, 0.5, f"Error during dimensionality reduction: {e}", 
                horizontalalignment='center', verticalalignment='center')
        if output_file:
            plt.savefig(output_file, dpi=300)
        if show_plot:
            plt.show()
        else:
            plt.close()
        return fig


def visualize_diarization_with_embeddings(pipeline, audio_path, output_dir, base_filename=None):
    """
    Create comprehensive diarization visualization including segment timeline and speaker embeddings
    
    Args:
        pipeline: Diarization pipeline
        audio_path: Path to audio file
        output_dir: Directory to save visualizations
        base_filename: Base filename for output files (default: derived from audio_path)
        
    Returns:
        tuple: Paths to created visualization files
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get base filename if not provided
    if base_filename is None:
        base_filename = os.path.basename(audio_path).split('.')[0]
    
    # Process audio with pipeline
    try:
        # Run diarization
        diarization = pipeline(audio_path)
        
        # Convert to list format for timeline visualization
        segments = []
        for segment, track, speaker in diarization.itertracks(yield_label=True):
            segments.append({
                "speaker": speaker,
                "start": segment.start,
                "end": segment.end,
                "duration": segment.duration
            })
        
        # Create timeline visualization
        timeline_file = os.path.join(output_dir, f"{base_filename}_timeline.png")
        visualize_diarization(
            segments, 
            timeline_file, 
            title=f"Speaker Diarization - {base_filename}"
        )
        
        # Extract and visualize embeddings
        embeddings, labels = extract_speaker_embeddings(pipeline, audio_path)
        
        # Create embedding visualization (try UMAP first, fall back to PCA)
        embedding_file = os.path.join(output_dir, f"{base_filename}_embeddings.png")
        if UMAP_AVAILABLE:
            visualize_embeddings_umap(
                embeddings,
                labels,
                embedding_file,
                title=f"Speaker Embeddings - {base_filename}"
            )
        else:
            visualize_embeddings_pca(
                embeddings,
                labels,
                embedding_file,
                title=f"Speaker Embeddings - {base_filename}"
            )
        
        return timeline_file, embedding_file
    
    except Exception as e:
        print(f"Error creating visualizations: {e}")
        return None, None