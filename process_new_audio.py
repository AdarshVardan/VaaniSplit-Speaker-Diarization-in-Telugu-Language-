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

from get_torchaudio_info import get_torchaudio_info
from preprocess_audio import preprocess_audio
from visualize_diarization import visualize_diarization

def process_new_audio123(pipeline, audio_file, output_file=None, return_timeline=False):
    """
    Process a new audio file using the trained pipeline
    
    Args:
        pipeline: Diarization pipeline
        audio_file: Path to audio file
        output_file: Path to save results (None = don't save)
        return_timeline: Whether to return timeline object
        
    Returns:
        list or tuple: Diarization results, optionally with timeline
    """
    # Validate input file
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"Audio file not found: {audio_file}")
    
    # Validate pipeline
    if pipeline is None:
        raise ValueError("Pipeline not initialized")
    
    try:
        # Check audio file format and duration
        info = get_torchaudio_info(audio_file)
        if info is None:
            print(f"Warning: Could not get audio info for {audio_file}. Continuing anyway.")
        else:
            audio_duration = info.num_frames / info.sample_rate
            print(f"Processing audio file: {audio_file} (duration: {audio_duration:.2f} seconds)")
            
            # Warn if audio is very long
            if audio_duration > 1800:  # 30 minutes
                print(f"Warning: Long audio file detected ({audio_duration/60:.1f} minutes). "
                      f"Processing may take some time.")
        
        # Preprocess the audio file
        print(f"Preprocessing audio file: {audio_file}")
        
        # Create temp directory for preprocessing
        import tempfile
        with tempfile.TemporaryDirectory() as temp_dir:
            preprocessed_audio = os.path.join(temp_dir, os.path.basename(audio_file))
            preprocessed_audio = preprocess_audio(audio_file, preprocessed_audio)
            
            if preprocessed_audio is None:
                print("Warning: Audio preprocessing failed. Using original audio file.")
                preprocessed_audio = audio_file
            
            # Run diarization with progress updates
            print("Running speaker diarization...")
            start_time = datetime.now()
            
            # Run diarization
            diarization = pipeline(preprocessed_audio)
            
            # Calculate processing time
            end_time = datetime.now()
            elapsed_time = (end_time - start_time).total_seconds()
            
            if info is not None:
                processing_speed = audio_duration / elapsed_time
                print(f"Diarization completed in {elapsed_time:.2f} seconds "
                     f"({processing_speed:.2f}x real-time)")
            else:
                print(f"Diarization completed in {elapsed_time:.2f} seconds")
            
            # Count unique speakers
            speakers = set()
            for _, _, speaker in diarization.itertracks(yield_label=True):
                speakers.add(speaker)
            
            print(f"Detected {len(speakers)} speakers: {', '.join(sorted(speakers))}")
        
        # Format the output
        result = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            result.append({
                "speaker": speaker,
                "start": turn.start,
                "end": turn.end,
                "duration": turn.end - turn.start
            })
        
        # Sort by start time
        result.sort(key=lambda x: x["start"])
        
        # Save the result to a file if specified
        if output_file:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            
            # Save as JSON
            with open(output_file, 'w') as f:
                json.dump(result, f, indent=2)
            
            print(f"Diarization result saved to {output_file}")
        
        # Return result
        if return_timeline:
            return result, diarization
        return result
        
    except Exception as e:
        print(f"Error processing audio {audio_file}: {str(e)}")
        if return_timeline:
            return [], None
        return []
    
def process_new_audio123_emb(pipeline, audio_file, output_file=None, return_timeline=False,
                         embedding_output_dir=None, embedding_model="ecapa-tdnn", 
                         clustering_method="agglomerative"):
    """
    Process a new audio file using the trained pipeline
    
    Args:
        pipeline: Diarization pipeline
        audio_file: Path to audio file
        output_file: Path to save results (None = don't save)
        return_timeline: Whether to return timeline object
        embedding_output_dir: Directory to save embedding visualizations
        embedding_model: Type of embedding model used
        clustering_method: Type of clustering method used
        
    Returns:
        list or tuple: Diarization results, optionally with timeline
    """
    # Validate input file
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"Audio file not found: {audio_file}")
    
    # Validate pipeline
    if pipeline is None:
        raise ValueError("Pipeline not initialized")
    
    try:
        # Check audio file format and duration
        info = get_torchaudio_info(audio_file)
        if info is None:
            print(f"Warning: Could not get audio info for {audio_file}. Continuing anyway.")
        else:
            audio_duration = info.num_frames / info.sample_rate
            print(f"Processing audio file: {audio_file} (duration: {audio_duration:.2f} seconds)")
            
            # Warn if audio is very long
            if audio_duration > 1800:  # 30 minutes
                print(f"Warning: Long audio file detected ({audio_duration/60:.1f} minutes). "
                      f"Processing may take some time.")
        
        # Preprocess the audio file
        print(f"Preprocessing audio file: {audio_file}")
        
        # Create temp directory for preprocessing
        import tempfile
        with tempfile.TemporaryDirectory() as temp_dir:
            preprocessed_audio = os.path.join(temp_dir, os.path.basename(audio_file))
            preprocessed_audio = preprocess_audio(audio_file, preprocessed_audio)
            
            if preprocessed_audio is None:
                print("Warning: Audio preprocessing failed. Using original audio file.")
                preprocessed_audio = audio_file
            
            # Run diarization with progress updates
            print(f"Running speaker diarization using {embedding_model} embeddings with {clustering_method} clustering...")
            start_time = datetime.now()
            
            # Run diarization
            diarization = pipeline(preprocessed_audio)
            
            # Calculate processing time
            end_time = datetime.now()
            elapsed_time = (end_time - start_time).total_seconds()
            
            if info is not None:
                processing_speed = audio_duration / elapsed_time
                print(f"Diarization completed in {elapsed_time:.2f} seconds "
                     f"({processing_speed:.2f}x real-time)")
            else:
                print(f"Diarization completed in {elapsed_time:.2f} seconds")
            
            # Count unique speakers
            speakers = set()
            for _, _, speaker in diarization.itertracks(yield_label=True):
                speakers.add(speaker)
            
            print(f"Detected {len(speakers)} speakers: {', '.join(sorted(speakers))}")
        
        # Format the output
        result = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            result.append({
                "speaker": speaker,
                "start": turn.start,
                "end": turn.end,
                "duration": turn.end - turn.start
            })
        
        # Sort by start time
        result.sort(key=lambda x: x["start"])
        
        # Save the result to a file if specified
        if output_file:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            
            # Save as JSON
            with open(output_file, 'w') as f:
                json.dump(result, f, indent=2)
            
            print(f"Diarization result saved to {output_file}")
        
        # Extract and visualize embeddings if requested
        if embedding_output_dir:
            try:
                os.makedirs(embedding_output_dir, exist_ok=True)
                
                # Extract embeddings for visualization
                from sklearn.decomposition import PCA
                from sklearn.manifold import TSNE, MDS
                import umap
                
                # For embedding visualization, we need to extract speaker embeddings
                # Get segments
                segments = []
                for segment_info in result:
                    segment = Segment(segment_info["start"], segment_info["end"])
                    segments.append((segment, segment_info["speaker"]))
                
                if hasattr(pipeline, 'embedding') and hasattr(pipeline, 'embedding_crop'):
                    embeddings = []
                    speakers = []
                    waveform, sr = sf.read(preprocessed_audio)
                    waveform = torch.tensor(waveform).unsqueeze(0)
                    
                    # Limit to reasonable number of segments to avoid memory issues
                    max_segments = min(100, len(segments))
                    print(f"Extracting embeddings for {max_segments} segments...")
                    
                    for segment, speaker in segments[:max_segments]:
                        try:
                            # Extract embedding for segment
                            chunk = Segment(segment.start, segment.end)
                            embedding = pipeline.embedding_crop.crop(waveform, sr, chunk)
                            embeddings.append(embedding.cpu().numpy().flatten())
                            speakers.append(speaker)
                        except Exception as emb_err:
                            print(f"  - Error extracting embedding for segment: {emb_err}")
                    
                    if len(embeddings) > 2:
                        # Reduce dimensionality for visualization
                        embeddings_array = np.array(embeddings)
                        
                        # Try different dimensionality reduction techniques
                        try:
                            # UMAP (Uniform Manifold Approximation and Projection)
                            reducer = umap.UMAP(n_components=2, random_state=42)
                            umap_embeddings = reducer.fit_transform(embeddings_array)
                            
                            # t-SNE
                            tsne = TSNE(n_components=2, random_state=42)
                            tsne_embeddings = tsne.fit_transform(embeddings_array)
                            
                            # Save embedding data
                            embedding_data = {
                                "umap": umap_embeddings.tolist(),
                                "tsne": tsne_embeddings.tolist(),
                                "speakers": speakers,
                                "embedding_model": embedding_model,
                                "clustering_method": clustering_method
                            }
                            
                            # Save to file
                            with open(os.path.join(embedding_output_dir, "embeddings.json"), 'w') as f:
                                json.dump(embedding_data, f, indent=2)
                            
                            # Visualize UMAP embeddings
                            try:
                                fig, ax = plt.subplots(figsize=(10, 8))
                                
                                # Get unique speakers for color mapping
                                unique_speakers = sorted(set(speakers))
                                colors = plt.cm.get_cmap('tab10', len(unique_speakers))
                                
                                # Plot points
                                for i, (point, speaker) in enumerate(zip(umap_embeddings, speakers)):
                                    speaker_idx = unique_speakers.index(speaker)
                                    ax.scatter(point[0], point[1], color=colors(speaker_idx), 
                                              label=speaker if speakers.index(speaker) == i else "")
                                
                                # Add labels and legend
                                ax.set_title(f"UMAP Visualization of Speaker Embeddings\n({embedding_model}, {clustering_method})")
                                ax.set_xlabel("Dimension 1")
                                ax.set_ylabel("Dimension 2")
                                handles, labels = ax.get_legend_handles_labels()
                                by_label = dict(zip(labels, handles))
                                ax.legend(by_label.values(), by_label.keys(), bbox_to_anchor=(1.05, 1), loc='upper left')
                                
                                # Save figure
                                plt.tight_layout()
                                plt.savefig(os.path.join(embedding_output_dir, "umap_visualization.png"), dpi=300)
                                plt.close(fig)
                                
                                # Visualize t-SNE embeddings
                                fig, ax = plt.subplots(figsize=(10, 8))
                                
                                # Plot points
                                for i, (point, speaker) in enumerate(zip(tsne_embeddings, speakers)):
                                    speaker_idx = unique_speakers.index(speaker)
                                    ax.scatter(point[0], point[1], color=colors(speaker_idx), 
                                              label=speaker if speakers.index(speaker) == i else "")
                                
                                # Add labels and legend
                                ax.set_title(f"t-SNE Visualization of Speaker Embeddings\n({embedding_model}, {clustering_method})")
                                ax.set_xlabel("Dimension 1")
                                ax.set_ylabel("Dimension 2")
                                handles, labels = ax.get_legend_handles_labels()
                                by_label = dict(zip(labels, handles))
                                ax.legend(by_label.values(), by_label.keys(), bbox_to_anchor=(1.05, 1), loc='upper left')
                                
                                # Save figure
                                plt.tight_layout()
                                plt.savefig(os.path.join(embedding_output_dir, "tsne_visualization.png"), dpi=300)
                                plt.close(fig)
                                
                                print(f"Embedding visualizations saved to {embedding_output_dir}")
                            except Exception as viz_err:
                                print(f"  - Error creating embedding visualizations: {viz_err}")
                        except Exception as dim_red_err:
                            print(f"  - Error performing dimensionality reduction: {dim_red_err}")
                    else:
                        print("  - Not enough segments for embedding visualization")
                else:
                    print("  - Pipeline does not have required components for embedding extraction")
            except Exception as e:
                print(f"  - Error processing embeddings: {e}")
        
        # Return result
        if return_timeline:
            return result, diarization
        return result
        
    except Exception as e:
        print(f"Error processing audio {audio_file}: {str(e)}")
        if return_timeline:
            return [], None
        return []