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
from sklearn.metrics import confusion_matrix
import seaborn as sns

from get_torchaudio_info import get_torchaudio_info
from visualize_diarization import visualize_diarization,visualize_diarization_emb,extract_speaker_embeddings,visualize_embeddings_pca,visualize_embeddings_umap
from preprocess_audio import preprocess_audio  # Using your existing preprocessing function

def evaluate_model123(pipeline, database, evaluation_output_dir=None, max_test_files=None, 
                      collar=0.25, apply_preprocessing=True, preprocessing_output_dir=None):
    """
    Evaluate the pipeline on the test set
    
    Args:
        pipeline: Diarization pipeline
        database: Database object
        evaluation_output_dir: Directory to save evaluation results
        max_test_files: Maximum number of test files to evaluate (None = all)
        collar: Collar tolerance in seconds for DER calculation (default: 0.25s)
        apply_preprocessing: Whether to apply audio preprocessing before evaluation
        preprocessing_output_dir: Directory to save preprocessed audio files
        
    Returns:
        dict: Evaluation results with detailed error analysis
    """
    # Create output directories if specified
    if evaluation_output_dir:
        os.makedirs(evaluation_output_dir, exist_ok=True)
        
    if preprocessing_output_dir and apply_preprocessing:
        os.makedirs(preprocessing_output_dir, exist_ok=True)
    
    # Initialize DER metric with collar tolerance
    metric = DiarizationErrorRate(collar=collar)
    
    # Ensure test data exists
    if len(database._test) == 0:
        print("ERROR: No test data found. Cannot evaluate model.")
        return {
            "error": "No test data found",
            "average_der": None,
            "file_results": {}
        }
    
    # Get test items
    test_items = list(database.test())
    
    # Limit number of files if specified
    if max_test_files is not None and max_test_files > 0:
        print(f"Limiting evaluation to {max_test_files} files (out of {len(test_items)})")
        test_items = test_items[:max_test_files]
    
    # Evaluate on test set
    print("\nEvaluating model on test set...")
    start_time = datetime.now()
    
    total_der = 0
    file_ders = {}
    count = 0
    
    # Error component tracking
    total_confusion = 0
    total_false_alarm = 0
    total_missed_detection = 0
    
    # Speaker statistics
    speaker_counts = []
    duration_stats = []
    
    # Process test files in parallel with a thread pool
    max_workers = min(4, os.cpu_count())
    
    def process_test_file(item_idx):
        item = test_items[item_idx]
        uri = item['uri']
        result = {
            "uri": uri,
            "success": False
        }
        
        try:
            # Get reference annotation
            reference = item['annotation']
            
            # Preprocess audio if required
            audio_path = item['audio']
            if apply_preprocessing and preprocessing_output_dir:
                # Create file-specific output directory
                file_preprocessing_dir = os.path.join(preprocessing_output_dir, uri)
                os.makedirs(file_preprocessing_dir, exist_ok=True)
                
                # Generate output path for preprocessed audio
                audio_basename = os.path.basename(audio_path)
                preprocessed_path = os.path.join(file_preprocessing_dir, f"preprocessed_{audio_basename}")
                
                # Apply preprocessing
                if not os.path.exists(preprocessed_path):
                    print(f"Preprocessing audio for {uri}...")
                    preprocessed_path = preprocess_audio(
                        audio_path, 
                        output_file=preprocessed_path,
                        highpass_cutoff=80, 
                        lowpass_cutoff=3400
                    )
                    
                # Use preprocessed audio if available
                if preprocessed_path and os.path.exists(preprocessed_path):
                    audio_path = preprocessed_path
            
            # Run diarization
            hypothesis = pipeline(audio_path)
            
            # Calculate DER
            uem = item.get('annotated', None)
            file_der = metric(reference, hypothesis, uem=uem)
            
            # Get detailed error components
            detailed_metric = metric.compute_components(reference, hypothesis, uem=uem)
            confusion = detailed_metric['confusion'] / detailed_metric['total']
            false_alarm = detailed_metric['false alarm'] / detailed_metric['total']
            missed_detection = detailed_metric['missed detection'] / detailed_metric['total']
            
            # Track speaker counts and durations
            num_ref_speakers = len(reference.labels())
            num_hyp_speakers = len(hypothesis.labels())
            
            # Calculate total duration per speaker in reference
            ref_speaker_durations = {}
            for segment, track, speaker in reference.itertracks(yield_label=True):
                if speaker not in ref_speaker_durations:
                    ref_speaker_durations[speaker] = 0
                ref_speaker_durations[speaker] += segment.duration
            
            # Calculate confusion matrix between reference and hypothesis speakers
            ref_labels = sorted(reference.labels())
            hyp_labels = sorted(hypothesis.labels())
            
            # Create mapping of speakers to indices
            ref_idx = {label: i for i, label in enumerate(ref_labels)}
            hyp_idx = {label: i for i, label in enumerate(hyp_labels)}
            
            # Initialize confusion matrix
            conf_mat = np.zeros((len(ref_labels), len(hyp_labels)))
            
            # Compute overlap durations between reference and hypothesis speakers
            for ref_segment, ref_track, ref_speaker in reference.itertracks(yield_label=True):
                for hyp_segment, hyp_track, hyp_speaker in hypothesis.itertracks(yield_label=True):
                    # Calculate intersection of segments
                    intersection = ref_segment & hyp_segment
                    if intersection:
                        r_idx = ref_idx[ref_speaker]
                        h_idx = hyp_idx[hyp_speaker]
                        conf_mat[r_idx, h_idx] += intersection.duration
            
            # Store results
            result.update({
                "success": True,
                "der": file_der,
                "confusion": confusion,
                "false_alarm": false_alarm,
                "missed_detection": missed_detection,
                "num_ref_speakers": num_ref_speakers,
                "num_hyp_speakers": num_hyp_speakers,
                "ref_speaker_durations": ref_speaker_durations,
                "speaker_confusion_matrix": conf_mat.tolist(),
                "ref_labels": ref_labels,
                "hyp_labels": hyp_labels
            })
            
            # Save individual results if output directory provided
            if evaluation_output_dir:
                file_output_dir = os.path.join(evaluation_output_dir, uri)
                os.makedirs(file_output_dir, exist_ok=True)
                
                # Export results in different formats
                # Save as JSON
                json_output = os.path.join(file_output_dir, f"{uri}_diarization.json")
                segments = []
                for segment, track, speaker in hypothesis.itertracks(yield_label=True):
                    segments.append({
                        "speaker": speaker,
                        "start": segment.start,
                        "end": segment.end,
                        "duration": segment.duration
                    })
                with open(json_output, 'w') as f:
                    json.dump(segments, f, indent=2)
                
                # Save as RTTM
                rttm_file = os.path.join(file_output_dir, f"{uri}_diarization.rttm")
                with open(rttm_file, 'w') as f:
                    for segment, track, speaker in hypothesis.itertracks(yield_label=True):
                        f.write(f"SPEAKER {uri} 1 {segment.start:.3f} {segment.duration:.3f} <NA> <NA> {speaker} <NA> <NA>\n")
                
                # Save reference RTTM for comparison
                ref_rttm_file = os.path.join(file_output_dir, f"{uri}_reference.rttm")
                with open(ref_rttm_file, 'w') as f:
                    for segment, track, speaker in reference.itertracks(yield_label=True):
                        f.write(f"SPEAKER {uri} 1 {segment.start:.3f} {segment.duration:.3f} <NA> <NA> {speaker} <NA> <NA>\n")
                
                # Visualize diarization
                viz_file = os.path.join(file_output_dir, f"{uri}_visualization.png")
                try:
                    from pyannote.core.notebook import Notebook
                    fig = plt.figure(figsize=(10, 5))
                    # Plot reference
                    plt.subplot(211)
                    Notebook.plot_annotation(reference, legend=True, time=True)
                    plt.title(f"Reference Annotation for {uri}")
                    # Plot hypothesis
                    plt.subplot(212)
                    Notebook.plot_annotation(hypothesis, legend=True, time=True)
                    plt.title(f"Diarization Result for {uri} (DER: {file_der:.3f})")
                    plt.tight_layout()
                    fig.savefig(viz_file, dpi=300)
                    plt.close(fig)
                except Exception as viz_error:
                    # Fall back to custom visualization function
                    print(f"  - Error in visualization: {viz_error}")
                    try:
                        # Try our custom visualization function
                        visualize_diarization(segments, viz_file, title=f"Diarization Result for {uri}")
                    except Exception as custom_viz_error:
                        print(f"  - Error in custom visualization: {custom_viz_error}")
                
                # Visualize confusion matrix
                try:
                    if len(ref_labels) > 0 and len(hyp_labels) > 0:
                        conf_mat_file = os.path.join(file_output_dir, f"{uri}_confusion_matrix.png")
                        fig, ax = plt.subplots(figsize=(10, 8))
                        sns.heatmap(conf_mat, annot=True, fmt=".2f", 
                                   xticklabels=hyp_labels, yticklabels=ref_labels, ax=ax)
                        plt.title(f"Speaker Confusion Matrix for {uri}")
                        plt.xlabel("Hypothesis Speakers")
                        plt.ylabel("Reference Speakers")
                        plt.tight_layout()
                        fig.savefig(conf_mat_file, dpi=300)
                        plt.close(fig)
                except Exception as cm_error:
                    print(f"  - Error visualizing confusion matrix: {cm_error}")
                    
                # Save error components breakdown
                error_components_file = os.path.join(file_output_dir, f"{uri}_error_components.json")
                with open(error_components_file, 'w') as f:
                    json.dump({
                        "confusion": confusion,
                        "false_alarm": false_alarm,
                        "missed_detection": missed_detection,
                        "total_der": file_der
                    }, f, indent=2)
                
        except Exception as e:
            import traceback
            print(f"  - Error processing {uri}: {e}")
            traceback.print_exc()
            result["error"] = str(e)
            
        return result
    
    # Process files sequentially for clearer logging
    all_results = []
    for i in range(len(test_items)):
        print(f"Processing test file {i+1}/{len(test_items)}: {test_items[i]['uri']}")
        result = process_test_file(i)
        all_results.append(result)
        if result["success"]:
            print(f"  - DER for {result['uri']}: {result['der']:.3f}")
            
    # Aggregate results
    for result in all_results:
        if result["success"]:
            file_ders[result["uri"]] = result["der"]
            total_der += result["der"]
            
            # Track error components
            total_confusion += result["confusion"]
            total_false_alarm += result["false_alarm"]
            total_missed_detection += result["missed_detection"]
            
            # Track speaker statistics
            speaker_counts.append({
                "uri": result["uri"],
                "ref_speakers": result["num_ref_speakers"],
                "hyp_speakers": result["num_hyp_speakers"]
            })
            
            # Track duration statistics
            for speaker, duration in result["ref_speaker_durations"].items():
                duration_stats.append({
                    "uri": result["uri"],
                    "speaker": speaker,
                    "duration": duration
                })
                
            count += 1
    
    # Calculate elapsed time
    end_time = datetime.now()
    elapsed_time = (end_time - start_time).total_seconds()
    
    # Process results
    if count > 0:
        avg_der = total_der / count
        avg_confusion = total_confusion / count
        avg_false_alarm = total_false_alarm / count
        avg_missed_detection = total_missed_detection / count
        
        print(f"\nAverage DER on test set: {avg_der:.3f} (successfully evaluated {count}/{len(test_items)} files)")
        print(f"Average confusion: {avg_confusion:.3f}")
        print(f"Average false alarm: {avg_false_alarm:.3f}")
        print(f"Average missed detection: {avg_missed_detection:.3f}")
        
        # Get details of valid DER values
        valid_ders = {k: v for k, v in file_ders.items() if isinstance(v, (int, float))}
        if valid_ders:
            best_file = min(valid_ders.items(), key=lambda x: x[1])
            worst_file = max(valid_ders.items(), key=lambda x: x[1])
            
            print(f"Best performing file: {best_file[0]} (DER = {best_file[1]:.3f})")
            print(f"Worst performing file: {worst_file[0]} (DER = {worst_file[1]:.3f})")
        
        # Create detailed evaluation report
        results = {
            "average_der": avg_der,
            "error_components": {
                "confusion": avg_confusion,
                "false_alarm": avg_false_alarm,
                "missed_detection": avg_missed_detection
            },
            "test_files": count,
            "processing_time_seconds": elapsed_time,
            "file_results": file_ders,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "collar": collar,
            "speaker_statistics": speaker_counts,
            "duration_statistics": duration_stats
        }
        
        if valid_ders:
            results["best_file"] = {"uri": best_file[0], "der": best_file[1]}
            results["worst_file"] = {"uri": worst_file[0], "der": worst_file[1]}
        
        # Save evaluation results if output directory provided
        if evaluation_output_dir:
            results_file = os.path.join(evaluation_output_dir, "evaluation_results.json")
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)
            
            # Visualize overall error components
            try:
                error_components_fig = os.path.join(evaluation_output_dir, "error_components.png")
                labels = ['Confusion', 'False Alarm', 'Missed Detection']
                values = [avg_confusion, avg_false_alarm, avg_missed_detection]
                
                fig, ax = plt.subplots(figsize=(10, 6))
                bars = ax.bar(labels, values, color=['#3274A1', '#E1812C', '#D62728'])
                
                ax.set_ylim(0, max(values) * 1.2)
                ax.set_ylabel('Error Rate')
                ax.set_title('DER Error Components')
                
                # Add value labels
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.3f}', ha='center', va='bottom')
                
                plt.tight_layout()
                fig.savefig(error_components_fig, dpi=300)
                plt.close(fig)
                
                # Visualize DER distribution
                der_dist_fig = os.path.join(evaluation_output_dir, "der_distribution.png")
                fig, ax = plt.subplots(figsize=(12, 6))
                
                # Sort DERs for better visualization
                sorted_ders = sorted(valid_ders.items(), key=lambda x: x[1])
                uris = [x[0] for x in sorted_ders]
                ders = [x[1] for x in sorted_ders]
                
                # Truncate URIs for readability
                short_uris = [uri[-15:] if len(uri) > 15 else uri for uri in uris]
                
                ax.bar(short_uris, ders, color='#3274A1')
                ax.axhline(y=avg_der, color='r', linestyle='-', label=f'Average DER: {avg_der:.3f}')
                
                plt.xticks(rotation=90)
                ax.set_xlabel('Files')
                ax.set_ylabel('DER')
                ax.set_title('DER Distribution Across Test Files')
                ax.legend()
                
                plt.tight_layout()
                fig.savefig(der_dist_fig, dpi=300)
                plt.close(fig)
                
                # Visualize speaker count correlation
                if len(speaker_counts) > 0:
                    speaker_fig = os.path.join(evaluation_output_dir, "speaker_count_analysis.png")
                    fig, ax = plt.subplots(figsize=(10, 6))
                    
                    # Extract data
                    uris = [item["uri"] for item in speaker_counts]
                    ref_counts = [item["ref_speakers"] for item in speaker_counts]
                    hyp_counts = [item["hyp_speakers"] for item in speaker_counts]
                    
                    # Calculate absolute difference in speaker count
                    count_diff = [abs(ref - hyp) for ref, hyp in zip(ref_counts, hyp_counts)]
                    
                    # Map to corresponding DERs
                    speaker_ders = [file_ders.get(uri, 0) for uri in uris]
                    
                    # Create scatter plot
                    scatter = ax.scatter(ref_counts, speaker_ders, 
                                       c=count_diff, cmap='viridis', 
                                       alpha=0.7, s=100)
                    
                    # Add colorbar
                    cbar = plt.colorbar(scatter)
                    cbar.set_label('|Reference - Hypothesis| Speaker Count')
                    
                    # Add labels and title
                    ax.set_xlabel('Number of Reference Speakers')
                    ax.set_ylabel('DER')
                    ax.set_title('Correlation: Number of Speakers vs. DER')
                    
                    # Add regression line
                    if len(ref_counts) > 1:
                        z = np.polyfit(ref_counts, speaker_ders, 1)
                        p = np.poly1d(z)
                        ax.plot(sorted(ref_counts), p(sorted(ref_counts)), 
                               "r--", alpha=0.7, label=f'Trend: y={z[0]:.3f}x+{z[1]:.3f}')
                        ax.legend()
                    
                    plt.tight_layout()
                    fig.savefig(speaker_fig, dpi=300)
                    plt.close(fig)
                
            except Exception as viz_error:
                print(f"Error creating visualizations: {viz_error}")
            
            print(f"Evaluation results saved to {results_file}")
        
        return results
    else:
        print("No test files were evaluated successfully.")
        return {
            "error": "No test files were evaluated successfully",
            "file_results": file_ders,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
def evaluate_model123_emb(pipeline, database, evaluation_output_dir=None, max_test_files=None, 
                      collar=0.25, apply_preprocessing=True, preprocessing_output_dir=None):
    """
    Evaluate the pipeline on the test set with enhanced speaker embedding analysis
    
    Args:
        pipeline: Diarization pipeline
        database: Database object
        evaluation_output_dir: Directory to save evaluation results
        max_test_files: Maximum number of test files to evaluate (None = all)
        collar: Collar tolerance in seconds for DER calculation (default: 0.25s)
        apply_preprocessing: Whether to apply audio preprocessing before evaluation
        preprocessing_output_dir: Directory to save preprocessed audio files
        
    Returns:
        dict: Evaluation results with detailed error analysis
    """
    # Create output directories if specified
    if evaluation_output_dir:
        os.makedirs(evaluation_output_dir, exist_ok=True)
        
        # Create embedding visualization directory
        embeddings_dir = os.path.join(evaluation_output_dir, "embeddings")
        os.makedirs(embeddings_dir, exist_ok=True)
        
    if preprocessing_output_dir and apply_preprocessing:
        os.makedirs(preprocessing_output_dir, exist_ok=True)
    
    # Initialize DER metric with collar tolerance
    metric = DiarizationErrorRate(collar=collar)
    
    # Ensure test data exists
    if len(database._test) == 0:
        print("ERROR: No test data found. Cannot evaluate model.")
        return {
            "error": "No test data found",
            "average_der": None,
            "file_results": {}
        }
    
    # Get test items
    test_items = list(database.test())
    
    # Limit number of files if specified
    if max_test_files is not None and max_test_files > 0:
        print(f"Limiting evaluation to {max_test_files} files (out of {len(test_items)})")
        test_items = test_items[:max_test_files]
    
    # Evaluate on test set
    print("\nEvaluating model on test set...")
    start_time = datetime.now()
    
    total_der = 0
    file_ders = {}
    count = 0
    
    # Error component tracking
    total_confusion = 0
    total_false_alarm = 0
    total_missed_detection = 0
    
    # Speaker statistics
    speaker_counts = []
    duration_stats = []
    
    # Track files with high confusion error for further analysis
    high_confusion_files = []
    
    # Process test files in sequential mode for clearer logging
    all_results = []
    
    for i, item in enumerate(test_items):
        uri = item['uri']
        print(f"Processing test file {i+1}/{len(test_items)}: {uri}")
        
        result = {
            "uri": uri,
            "success": False
        }
        
        try:
            # Get reference annotation
            reference = item['annotation']
            
            # Preprocess audio if required
            audio_path = item['audio']
            if apply_preprocessing and preprocessing_output_dir:
                # Create file-specific output directory
                file_preprocessing_dir = os.path.join(preprocessing_output_dir, uri)
                os.makedirs(file_preprocessing_dir, exist_ok=True)
                
                # Generate output path for preprocessed audio
                audio_basename = os.path.basename(audio_path)
                preprocessed_path = os.path.join(file_preprocessing_dir, f"preprocessed_{audio_basename}")
                
                # Apply preprocessing
                if not os.path.exists(preprocessed_path):
                    print(f"Preprocessing audio for {uri}...")
                    preprocessed_path = preprocess_audio(
                        audio_path, 
                        output_file=preprocessed_path,
                        highpass_cutoff=80, 
                        lowpass_cutoff=3400
                    )
                    
                # Use preprocessed audio if available
                if preprocessed_path and os.path.exists(preprocessed_path):
                    audio_path = preprocessed_path
            
            # Run diarization
            hypothesis = pipeline(audio_path)
            
            # Calculate DER
            uem = item.get('annotated', None)
            file_der = metric(reference, hypothesis, uem=uem)
            
            # Get detailed error components
            detailed_metric = metric.compute_components(reference, hypothesis, uem=uem)
            confusion = detailed_metric['confusion'] / detailed_metric['total']
            false_alarm = detailed_metric['false alarm'] / detailed_metric['total']
            missed_detection = detailed_metric['missed detection'] / detailed_metric['total']
            
            # Calculate confusion percentage of total DER
            confusion_percentage = (confusion / file_der) * 100 if file_der > 0 else 0
            
            # Track files with high confusion errors (more than 60% of total DER)
            if confusion_percentage > 60:
                high_confusion_files.append({
                    "uri": uri,
                    "der": file_der,
                    "confusion": confusion,
                    "confusion_percentage": confusion_percentage
                })
            
            # Track speaker counts and durations
            num_ref_speakers = len(reference.labels())
            num_hyp_speakers = len(hypothesis.labels())
            
            # Calculate total duration per speaker in reference
            ref_speaker_durations = {}
            for segment, track, speaker in reference.itertracks(yield_label=True):
                if speaker not in ref_speaker_durations:
                    ref_speaker_durations[speaker] = 0
                ref_speaker_durations[speaker] += segment.duration
            
            # Calculate confusion matrix between reference and hypothesis speakers
            ref_labels = sorted(reference.labels())
            hyp_labels = sorted(hypothesis.labels())
            
            # Create mapping of speakers to indices
            ref_idx = {label: i for i, label in enumerate(ref_labels)}
            hyp_idx = {label: i for i, label in enumerate(hyp_labels)}
            
            # Initialize confusion matrix
            conf_mat = np.zeros((len(ref_labels), len(hyp_labels)))
            
            # Compute overlap durations between reference and hypothesis speakers
            for ref_segment, ref_track, ref_speaker in reference.itertracks(yield_label=True):
                for hyp_segment, hyp_track, hyp_speaker in hypothesis.itertracks(yield_label=True):
                    # Calculate intersection of segments
                    intersection = ref_segment & hyp_segment
                    if intersection:
                        r_idx = ref_idx[ref_speaker]
                        h_idx = hyp_idx[hyp_speaker]
                        conf_mat[r_idx, h_idx] += intersection.duration
            
            # Store results
            result.update({
                "success": True,
                "der": file_der,
                "confusion": confusion,
                "false_alarm": false_alarm,
                "missed_detection": missed_detection,
                "confusion_percentage": confusion_percentage,
                "num_ref_speakers": num_ref_speakers,
                "num_hyp_speakers": num_hyp_speakers,
                "ref_speaker_durations": ref_speaker_durations,
                "speaker_confusion_matrix": conf_mat.tolist(),
                "ref_labels": ref_labels,
                "hyp_labels": hyp_labels
            })
            
            # Save individual results if output directory provided
            if evaluation_output_dir:
                file_output_dir = os.path.join(evaluation_output_dir, uri)
                os.makedirs(file_output_dir, exist_ok=True)
                
                # Export results in different formats
                # Save as JSON
                json_output = os.path.join(file_output_dir, f"{uri}_diarization.json")
                segments = []
                for segment, track, speaker in hypothesis.itertracks(yield_label=True):
                    segments.append({
                        "speaker": speaker,
                        "start": segment.start,
                        "end": segment.end,
                        "duration": segment.duration
                    })
                with open(json_output, 'w') as f:
                    json.dump(segments, f, indent=2)
                
                # Save as RTTM
                rttm_file = os.path.join(file_output_dir, f"{uri}_diarization.rttm")
                with open(rttm_file, 'w') as f:
                    for segment, track, speaker in hypothesis.itertracks(yield_label=True):
                        f.write(f"SPEAKER {uri} 1 {segment.start:.3f} {segment.duration:.3f} <NA> <NA> {speaker} <NA> <NA>\n")
                
                # Save reference RTTM for comparison
                ref_rttm_file = os.path.join(file_output_dir, f"{uri}_reference.rttm")
                with open(ref_rttm_file, 'w') as f:
                    for segment, track, speaker in reference.itertracks(yield_label=True):
                        f.write(f"SPEAKER {uri} 1 {segment.start:.3f} {segment.duration:.3f} <NA> <NA> {speaker} <NA> <NA>\n")
                
                # Visualize diarization
                viz_file = os.path.join(file_output_dir, f"{uri}_visualization.png")
                try:
                    from pyannote.core.notebook import Notebook
                    fig = plt.figure(figsize=(10, 5))
                    # Plot reference
                    plt.subplot(211)
                    Notebook.plot_annotation(reference, legend=True, time=True)
                    plt.title(f"Reference Annotation for {uri}")
                    # Plot hypothesis
                    plt.subplot(212)
                    Notebook.plot_annotation(hypothesis, legend=True, time=True)
                    plt.title(f"Diarization Result for {uri} (DER: {file_der:.3f})")
                    plt.tight_layout()
                    fig.savefig(viz_file, dpi=300)
                    plt.close(fig)
                except Exception as viz_error:
                    # Fall back to custom visualization function
                    print(f"  - Error in visualization: {viz_error}")
                    try:
                        # Try our custom visualization function
                        visualize_diarization_emb(segments, viz_file, title=f"Diarization Result for {uri}")
                    except Exception as custom_viz_error:
                        print(f"  - Error in custom visualization: {custom_viz_error}")
                
                # Visualize confusion matrix
                try:
                    if len(ref_labels) > 0 and len(hyp_labels) > 0:
                        conf_mat_file = os.path.join(file_output_dir, f"{uri}_confusion_matrix.png")
                        fig, ax = plt.subplots(figsize=(10, 8))
                        sns.heatmap(conf_mat, annot=True, fmt=".2f", 
                                   xticklabels=hyp_labels, yticklabels=ref_labels, ax=ax)
                        plt.title(f"Speaker Confusion Matrix for {uri}")
                        plt.xlabel("Hypothesis Speakers")
                        plt.ylabel("Reference Speakers")
                        plt.tight_layout()
                        fig.savefig(conf_mat_file, dpi=300)
                        plt.close(fig)
                except Exception as cm_error:
                    print(f"  - Error visualizing confusion matrix: {cm_error}")
                    
                # Save error components breakdown
                error_components_file = os.path.join(file_output_dir, f"{uri}_error_components.json")
                with open(error_components_file, 'w') as f:
                    json.dump({
                        "confusion": confusion,
                        "false_alarm": false_alarm,
                        "missed_detection": missed_detection,
                        "total_der": file_der,
                        "confusion_percentage": confusion_percentage
                    }, f, indent=2)
                
                # Create embedding visualizations if confusion is high
                if confusion_percentage > 50:
                    print(f"  High confusion detected ({confusion_percentage:.1f}%), generating embedding visualizations...")
                    
                    # Create embeddings directory for this file
                    file_embeddings_dir = os.path.join(embeddings_dir, uri)
                    os.makedirs(file_embeddings_dir, exist_ok=True)
                    
                    try:
                        # Extract embeddings
                        embeddings, labels = extract_speaker_embeddings(pipeline, audio_path)
                        
                        if len(embeddings) > 0:
                            # Create UMAP visualization
                            try:
                                umap_file = os.path.join(file_embeddings_dir, f"{uri}_umap.png")
                                visualize_embeddings_umap(
                                    embeddings, 
                                    labels, 
                                    umap_file,
                                    title=f"Speaker Embeddings (UMAP) - {uri}"
                                )
                                print(f"  UMAP visualization saved to {umap_file}")
                            except Exception as umap_error:
                                print(f"  Error in UMAP visualization: {umap_error}")
                                
                                # Fall back to PCA
                                try:
                                    pca_file = os.path.join(file_embeddings_dir, f"{uri}_pca.png")
                                    visualize_embeddings_pca(
                                        embeddings, 
                                        labels, 
                                        pca_file,
                                        title=f"Speaker Embeddings (PCA) - {uri}"
                                    )
                                    print(f"  PCA visualization saved to {pca_file}")
                                except Exception as pca_error:
                                    print(f"  Error in PCA visualization: {pca_error}")
                        else:
                            print(f"  No embeddings extracted for {uri}")
                    except Exception as emb_error:
                        print(f"  Error extracting embeddings: {emb_error}")
                
        except Exception as e:
            import traceback
            print(f"  - Error processing {uri}: {e}")
            traceback.print_exc()
            result["error"] = str(e)
            
        all_results.append(result)
        if result["success"]:
            print(f"  - DER for {uri}: {result['der']:.3f} (Confusion: {result['confusion']:.3f}, {result['confusion_percentage']:.1f}% of total)")
            
    # Aggregate results
    for result in all_results:
        if result["success"]:
            file_ders[result["uri"]] = result["der"]
            total_der += result["der"]
            
            # Track error components
            total_confusion += result["confusion"]
            total_false_alarm += result["false_alarm"]
            total_missed_detection += result["missed_detection"]
            
            # Track speaker statistics
            speaker_counts.append({
                "uri": result["uri"],
                "ref_speakers": result["num_ref_speakers"],
                "hyp_speakers": result["num_hyp_speakers"]
            })
            
            # Track duration statistics
            for speaker, duration in result["ref_speaker_durations"].items():
                duration_stats.append({
                    "uri": result["uri"],
                    "speaker": speaker,
                    "duration": duration
                })
                
            count += 1
    
    # Calculate elapsed time
    end_time = datetime.now()
    elapsed_time = (end_time - start_time).total_seconds()
    
    # Process results
    if count > 0:
        avg_der = total_der / count
        avg_confusion = total_confusion / count
        avg_false_alarm = total_false_alarm / count
        avg_missed_detection = total_missed_detection / count
        
        # Calculate confusion percentage of total DER
        avg_confusion_percentage = (avg_confusion / avg_der) * 100 if avg_der > 0 else 0
        
        print(f"\nAverage DER on test set: {avg_der:.3f} (successfully evaluated {count}/{len(test_items)} files)")
        print(f"Average confusion: {avg_confusion:.3f} ({avg_confusion_percentage:.1f}% of total DER)")
        print(f"Average false alarm: {avg_false_alarm:.3f}")
        print(f"Average missed detection: {avg_missed_detection:.3f}")
        
        # Get details of valid DER values
        valid_ders = {k: v for k, v in file_ders.items() if isinstance(v, (int, float))}
        if valid_ders:
            best_file = min(valid_ders.items(), key=lambda x: x[1])
            worst_file = max(valid_ders.items(), key=lambda x: x[1])
            
            print(f"Best performing file: {best_file[0]} (DER = {best_file[1]:.3f})")
            print(f"Worst performing file: {worst_file[0]} (DER = {worst_file[1]:.3f})")
            
        # Report on high confusion files
        if high_confusion_files:
            print("\nFiles with high confusion errors (>60% of total DER):")
            for file in sorted(high_confusion_files, key=lambda x: x["confusion_percentage"], reverse=True):
                print(f"  - {file['uri']}: DER={file['der']:.3f}, Confusion={file['confusion']:.3f} ({file['confusion_percentage']:.1f}%)")
        
        # Create detailed evaluation report
        results = {
            "average_der": avg_der,
            "error_components": {
                "confusion": avg_confusion,
                "false_alarm": avg_false_alarm,
                "missed_detection": avg_missed_detection,
                "confusion_percentage": avg_confusion_percentage
            },
            "test_files": count,
            "processing_time_seconds": elapsed_time,
            "file_results": file_ders,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "collar": collar,
            "speaker_statistics": speaker_counts,
            "duration_statistics": duration_stats,
            "high_confusion_files": high_confusion_files
        }
        
        if valid_ders:
            results["best_file"] = {"uri": best_file[0], "der": best_file[1]}
            results["worst_file"] = {"uri": worst_file[0], "der": worst_file[1]}
        
        # Save evaluation results if output directory provided
        if evaluation_output_dir:
            results_file = os.path.join(evaluation_output_dir, "evaluation_results.json")
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)
            
            # Visualize overall error components
            try:
                error_components_fig = os.path.join(evaluation_output_dir, "error_components.png")
                labels = ['Confusion', 'False Alarm', 'Missed Detection']
                values = [avg_confusion, avg_false_alarm, avg_missed_detection]
                
                fig, ax = plt.subplots(figsize=(10, 6))
                bars = ax.bar(labels, values, color=['#3274A1', '#E1812C', '#D62728'])
                
                ax.set_ylim(0, max(values) * 1.2)
                ax.set_ylabel('Error Rate')
                ax.set_title('DER Error Components')
                
                # Add value labels
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.3f}', ha='center', va='bottom')
                
                plt.tight_layout()
                fig.savefig(error_components_fig, dpi=300)
                plt.close(fig)
                
                # Create confusion percentage pie chart
                confusion_pie_fig = os.path.join(evaluation_output_dir, "confusion_percentage.png")
                fig, ax = plt.subplots(figsize=(8, 8))
                
                # Prepare data for pie chart
                error_types = ['Confusion', 'False Alarm', 'Missed Detection']
                error_values = [avg_confusion, avg_false_alarm, avg_missed_detection]
                error_percentages = [(v/avg_der)*100 if avg_der > 0 else 0 for v in error_values]
                
                # Create exploded pie chart with confusion slightly separated
                explode = (0.1, 0, 0)  # Explode the confusion slice
                
                ax.pie(
                    error_percentages, 
                    explode=explode,
                    labels=error_types, 
                    autopct='%1.1f%%',
                    shadow=True, 
                    startangle=90,
                    colors=['#3274A1', '#E1812C', '#D62728']
                )
                ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle
                plt.title('DER Error Component Distribution')
                
                plt.tight_layout()
                fig.savefig(confusion_pie_fig, dpi=300)
                plt.close(fig)
                
                # Visualize DER distribution
                der_dist_fig = os.path.join(evaluation_output_dir, "der_distribution.png")
                fig, ax = plt.subplots(figsize=(12, 6))
                
                # Sort DERs for better visualization
                sorted_ders = sorted(valid_ders.items(), key=lambda x: x[1])
                uris = [x[0] for x in sorted_ders]
                ders = [x[1] for x in sorted_ders]
                
                # Truncate URIs for readability
                short_uris = [uri[-15:] if len(uri) > 15 else uri for uri in uris]
                
                ax.bar(short_uris, ders, color='#3274A1')
                ax.axhline(y=avg_der, color='r', linestyle='-', label=f'Average DER: {avg_der:.3f}')
                
                plt.xticks(rotation=90)
                ax.set_xlabel('Files')
                ax.set_ylabel('DER')
                ax.set_title('DER Distribution Across Test Files')
                ax.legend()
                
                plt.tight_layout()
                fig.savefig(der_dist_fig, dpi=300)
                plt.close(fig)
                
                # Visualize speaker count correlation
                if len(speaker_counts) > 0:
                    speaker_fig = os.path.join(evaluation_output_dir, "speaker_count_analysis.png")
                    fig, ax = plt.subplots(figsize=(10, 6))
                    
                    # Extract data
                    uris = [item["uri"] for item in speaker_counts]
                    ref_counts = [item["ref_speakers"] for item in speaker_counts]
                    hyp_counts = [item["hyp_speakers"] for item in speaker_counts]
                    
                    # Calculate absolute difference in speaker count
                    count_diff = [abs(ref - hyp) for ref, hyp in zip(ref_counts, hyp_counts)]
                    
                    # Map to corresponding DERs
                    speaker_ders = [file_ders.get(uri, 0) for uri in uris]
                    
                    # Create scatter plot
                    scatter = ax.scatter(ref_counts, speaker_ders, 
                                       c=count_diff, cmap='viridis', 
                                       alpha=0.7, s=100)
                    
                    # Add colorbar
                    cbar = plt.colorbar(scatter)
                    cbar.set_label('|Reference - Hypothesis| Speaker Count')
                    
                    # Add labels and title
                    ax.set_xlabel('Number of Reference Speakers')
                    ax.set_ylabel('DER')
                    ax.set_title('Correlation: Number of Speakers vs. DER')
                    
                    # Add regression line
                    if len(ref_counts) > 1:
                        z = np.polyfit(ref_counts, speaker_ders, 1)
                        p = np.poly1d(z)
                        ax.plot(sorted(ref_counts), p(sorted(ref_counts)), 
                               "r--", alpha=0.7, label=f'Trend: y={z[0]:.3f}x+{z[1]:.3f}')
                        ax.legend()
                    
                    plt.tight_layout()
                    fig.savefig(speaker_fig, dpi=300)
                    plt.close(fig)
                
                # Create confusion analysis summary
                if high_confusion_files:
                    confusion_summary_file = os.path.join(evaluation_output_dir, "high_confusion_analysis.txt")
                    with open(confusion_summary_file, 'w') as f:
                        f.write("HIGH CONFUSION ERROR ANALYSIS\n")
                        f.write("============================\n\n")
                        f.write(f"Number of files with high confusion (>60% of total DER): {len(high_confusion_files)}\n\n")
                        
                        for file in sorted(high_confusion_files, key=lambda x: x["confusion_percentage"], reverse=True):
                            f.write(f"File: {file['uri']}\n")
                            f.write(f"  - DER: {file['der']:.4f}\n")
                            f.write(f"  - Confusion: {file['confusion']:.4f} ({file['confusion_percentage']:.1f}% of total DER)\n")
                            f.write("\n")
                        
                        f.write("\nRECOMMENDATIONS:\n")
                        f.write("1. Consider adjusting clustering threshold for these files\n")
                        f.write("2. Check speaker embeddings visualizations for potential overlap\n")
                        f.write("3. Increase min_cluster_size for better speaker separation\n")
                        f.write("4. Use cosine distance metric for speaker embedding comparison\n")
                
            except Exception as viz_error:
                print(f"Error creating visualizations: {viz_error}")
            
            print(f"Evaluation results saved to {results_file}")
        
        return results
    else:
        print("No test files were evaluated successfully.")
        return {
            "error": "No test files were evaluated successfully",
            "file_results": file_ders,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }