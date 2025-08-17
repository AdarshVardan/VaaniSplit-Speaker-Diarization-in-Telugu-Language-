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

from split_audio_and_annotations import split_audio_and_annotations,process_directory,force_delete_files_in_subdirectories,delete_data_files_in_subdirectories
from process_audio_and_annotations import process_audio_and_annotations
from prepare_data import prepare_data
from finetune_model import finetune_model,finetune_model_emb,finetune_model_new4,finetune_model_new3,finetune_model_new2,finetune_model_new1
from optimize_pipeline_parameters import optimize_pipeline_parameters,optimize_pipeline_parameters_emb
from create_diarization_pipeline import create_diarization_pipeline,create_diarization_pipeline_emb
from evaluate_model import evaluate_model123,evaluate_model123_emb
from process_new_audio import process_new_audio123,process_new_audio123_emb
from export import export_to_csv, export_to_rttm
from visualize_diarization import visualize_diarization,visualize_diarization_emb,extract_speaker_embeddings,visualize_embeddings_pca,visualize_embeddings_umap,visualize_diarization_with_embeddings
from get_torchaudio_info import get_torchaudio_info
from preprocess_audio import preprocess_audio

def run_full_pipeline123(data_dir, model_dir, batch_size, learning_rate, 
                     num_epochs, test_file=None, grid_search=False, 
                     max_test_files=None, chunk_minutes=20):
    """
    Run the complete speaker diarization pipeline from data preparation to evaluation
    
    Args:
        data_dir: Directory containing the data
        model_dir: Directory to save the model
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        num_epochs: Number of epochs to train
        test_file: Optional specific test file to process
        grid_search: Whether to perform grid search for parameter optimization
        max_test_files: Maximum number of test files to evaluate
        chunk_minutes: Length of each audio chunk in minutes (default: 20)
        
    Returns:
        dict: Dictionary with pipeline results
    """
    # Record start time
    pipeline_start_time = datetime.now()
    
    # Generate timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create directories
    os.makedirs(model_dir, exist_ok=True)
    optimization_dir = os.path.join(model_dir, "optimization")
    os.makedirs(optimization_dir, exist_ok=True)
    results_dir = os.path.join(model_dir, "results_" + timestamp)
    os.makedirs(results_dir, exist_ok=True)
    
    # Initialize results dictionary
    pipeline_results = {
        "timestamp": timestamp,
        "data_dir": data_dir,
        "model_dir": model_dir,
        "results_dir": results_dir,
        "parameters": {
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "num_epochs": num_epochs,
            "grid_search": grid_search,
            "chunk_minutes": chunk_minutes
        },
        "steps": {}
    }
    
    # Function to save current pipeline results
    def save_pipeline_results():
        with open(os.path.join(results_dir, "pipeline_results.json"), "w") as f:
            # Calculate elapsed time
            elapsed = (datetime.now() - pipeline_start_time).total_seconds()
            pipeline_results["elapsed_time"] = elapsed
            # Format as HH:MM:SS
            hours, remainder = divmod(elapsed, 3600)
            minutes, seconds = divmod(remainder, 60)
            pipeline_results["elapsed_time_formatted"] = f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}"
            
            json.dump(pipeline_results, f, indent=2)
    
    print("="*80)
    print("SPEAKER DIARIZATION PIPELINE")
    print("="*80)
    
    
    
    # Pre-step: Split audio and annotation files
    print(f"Preprocessing: Splitting audio and annotations into chunks ({chunk_minutes} minutes)...")
    try:
        split_audio_and_annotations(base_dir=data_dir, chunk_minutes=chunk_minutes)
        print("Audio and annotation splitting completed.\n")

    except Exception as e:
        print(f"Error in audio/annotation splitting: {e}")
        return {"status": "error", "stage": "splitting", "error": str(e)}
    
    
    print(f"Attempting to delete files in subdirectories of: {data_dir}")
    
    try:
        # First try standard deletion
        wav_deleted, txt_deleted = delete_data_files_in_subdirectories(data_dir)
        
        # If no files deleted, try force delete
        if not wav_deleted and not txt_deleted:
            print("No files deleted. Attempting force deletion...")
            wav_deleted, txt_deleted = force_delete_files_in_subdirectories(data_dir)
    
    except Exception as e:
        print(f"Deletion failed: {e}")
        print("Attempting force deletion...")
        wav_deleted, txt_deleted = force_delete_files_in_subdirectories(data_dir)

    # Print final summary
    print("\nFinal Deletion Summary:")
    print(f"Total .wav files deleted: {len(wav_deleted)}")
    print(f"Total .txt files deleted: {len(txt_deleted)}")

    process_directory(base_dir=data_dir)
    print("Speaker Renumbering also done.\n")

    # Step 1: Prepare data and database
    print("\nStep 1: Preparing data...")
    step_start_time = datetime.now()
    
    try:
        database = prepare_data(data_dir)
        
        # Update results
        pipeline_results["steps"]["data_preparation"] = {
            "status": "success",
            "train_files": len(database._train),
            "dev_files": len(database._development),
            "test_files": len(database._test),
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
    except Exception as e:
        print(f"Error in data preparation: {e}")
        pipeline_results["steps"]["data_preparation"] = {
            "status": "error",
            "error": str(e),
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
        return pipeline_results
    
    # Step 2: Fine-tune the model
    print("\nStep 2: Fine-tuning the model...")
    step_start_time = datetime.now()

    try:
        finetuned_model_path = finetune_model_new4(
            data_dir=data_dir,
            model_output_dir=model_dir,
            batch_size=batch_size,
            learning_rate=learning_rate,
            num_epochs=num_epochs
        )
        
        # Update results
        pipeline_results["steps"]["model_training"] = {
            "status": "success",
            "model_path": finetuned_model_path,
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
    except Exception as e:
        print(f"Error in model fine-tuning: {e}")
        pipeline_results["steps"]["model_training"] = {
            "status": "error",
            "error": str(e),
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
        return pipeline_results

    # Step 3: Optimize pipeline parameters
    print("\nStep 3: Optimizing pipeline parameters...")
    step_start_time = datetime.now()

    try:
        optimal_params = optimize_pipeline_parameters(
            finetuned_model_path, 
            database, 
            optimization_dir,
            grid_search=grid_search
        )
        
        # Update results
        pipeline_results["steps"]["parameter_optimization"] = {
            "status": "success",
            "parameters": optimal_params,
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
    except Exception as e:
        print(f"Error in parameter optimization: {e}")
        pipeline_results["steps"]["parameter_optimization"] = {
            "status": "error",
            "error": str(e),
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
        return pipeline_results

    # Step 4: Create diarization pipeline
    print("\nStep 4: Creating diarization pipeline...")
    step_start_time = datetime.now()

    try:
        pipeline = create_diarization_pipeline(finetuned_model_path, optimal_params)
        
        # Update results
        pipeline_results["steps"]["pipeline_creation"] = {
            "status": "success",
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
    except Exception as e:
        print(f"Error in pipeline creation: {e}")
        pipeline_results["steps"]["pipeline_creation"] = {
            "status": "error",
            "error": str(e),
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
        return pipeline_results

    # Step 5: Evaluate on test set
    print("\nStep 5: Evaluating on test set...")
    step_start_time = datetime.now()
    evaluation_dir = os.path.join(results_dir, "evaluation")

    try:
        evaluation_results = evaluate_model123(
            pipeline, 
            database, 
            evaluation_output_dir=evaluation_dir,
            max_test_files=max_test_files
        )
        
        # Update results
        pipeline_results["steps"]["model_evaluation"] = {
            "status": "success",
            "average_der": evaluation_results.get("average_der"),
            "test_files": evaluation_results.get("test_files"),
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
    except Exception as e:
        print(f"Error in model evaluation: {e}")
        pipeline_results["steps"]["model_evaluation"] = {
            "status": "error",
            "error": str(e),
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
        return pipeline_results
    #
    # Step 6: Process a specific test file if provided
    if test_file and os.path.exists(test_file):
        print(f"\nStep 6: Processing test file: {test_file}")
        step_start_time = datetime.now()
        
        try:
            file_id = os.path.basename(test_file).split('.')[0]
            
            # Create output directory for this file
            file_output_dir = os.path.join(results_dir, file_id)
            os.makedirs(file_output_dir, exist_ok=True)
            
            # Run diarization
            diarization_result, diarization_obj = process_new_audio123(
                pipeline, 
                test_file, 
                os.path.join(file_output_dir, f"{file_id}_diarization.json"),
                return_timeline=True
            )
            
            # Export to different formats
            csv_file = os.path.join(file_output_dir, f"{file_id}_diarization.csv")
            export_to_csv(diarization_result, csv_file)
            
            rttm_file = os.path.join(file_output_dir, f"{file_id}_diarization.rttm")
            export_to_rttm(diarization_result, rttm_file, file_id=file_id)
            
            # Visualize
            viz_file = os.path.join(file_output_dir, f"{file_id}_visualization.png")
            visualize_diarization(
                diarization_result,
                viz_file,
                title=f"Diarization Result for {file_id}"
            )
            
            # Generate audio duration information
            audio_info = get_torchaudio_info(test_file)
            audio_duration = None
            if audio_info is not None:
                audio_duration = audio_info.num_frames / audio_info.sample_rate
            
            pipeline_results["steps"]["test_file_processing"] = {
                "status": "success",
                "file_id": file_id,
                "output_dir": file_output_dir,
                "num_speakers": len(set(segment["speaker"] for segment in diarization_result)),
                "num_segments": len(diarization_result),
                "audio_duration": audio_duration,
                "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
            }
            save_pipeline_results()
            
            print(f"Test file processing completed. Results saved to {file_output_dir}")
        except Exception as e:
            print(f"Error processing test file: {e}")
            pipeline_results["steps"]["test_file_processing"] = {
                "status": "error",
                "error": str(e),
                "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
            }
            save_pipeline_results()
    
    # Calculate total pipeline time
    pipeline_end_time = datetime.now()
    total_time = (pipeline_end_time - pipeline_start_time).total_seconds()
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    print("\nSpeaker Diarization Pipeline completed!")
    print(f"Total execution time: {int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}")
    print(f"All results saved to {results_dir}")
    
    # Final results update
    pipeline_results["total_elapsed_seconds"] = total_time
    pipeline_results["total_elapsed_formatted"] = f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}"
    save_pipeline_results()
    
    return {
        "pipeline": pipeline,
        "database": database,
        "evaluation": evaluation_results,
        "model_dir": model_dir,
        "results_dir": results_dir,
        "pipeline_results": pipeline_results
    }
    
def run_full_pipeline123_emb(data_dir, model_dir, batch_size, learning_rate, 
                     num_epochs, test_file=None, grid_search=False, 
                     max_test_files=None, chunk_minutes=20):
    """
    Run the complete speaker diarization pipeline from data preparation to evaluation
    with enhanced embedding visualizations and confusion reduction
    
    Args:
        data_dir: Directory containing the data
        model_dir: Directory to save the model
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        num_epochs: Number of epochs to train
        test_file: Optional specific test file to process
        grid_search: Whether to perform grid search for parameter optimization
        max_test_files: Maximum number of test files to evaluate
        chunk_minutes: Length of each audio chunk in minutes (default: 20)
        
    Returns:
        dict: Dictionary with pipeline results
    """

    # Record start time
    pipeline_start_time = datetime.now()

    # Generate timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create directories
    os.makedirs(model_dir, exist_ok=True)
    optimization_dir = os.path.join(model_dir, "optimization")
    os.makedirs(optimization_dir, exist_ok=True)
    results_dir = os.path.join(model_dir, "results_" + timestamp)
    os.makedirs(results_dir, exist_ok=True)
    embeddings_dir = os.path.join(results_dir, "embeddings")
    os.makedirs(embeddings_dir, exist_ok=True)
    
    # Initialize results dictionary
    pipeline_results = {
        "timestamp": timestamp,
        "data_dir": data_dir,
        "model_dir": model_dir,
        "results_dir": results_dir,
        "parameters": {
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "num_epochs": num_epochs,
            "grid_search": grid_search,
            "chunk_minutes": chunk_minutes
        },
        "steps": {}
    }
    
    # Function to save current pipeline results
    def save_pipeline_results():
        with open(os.path.join(results_dir, "pipeline_results.json"), "w") as f:
            # Calculate elapsed time
            elapsed = (datetime.now() - pipeline_start_time).total_seconds()
            pipeline_results["elapsed_time"] = elapsed
            # Format as HH:MM:SS
            hours, remainder = divmod(elapsed, 3600)
            minutes, seconds = divmod(remainder, 60)
            pipeline_results["elapsed_time_formatted"] = f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}"
            # export to json format
            json.dump(pipeline_results, f, indent=2)
    
    print("="*80)
    print("SPEAKER DIARIZATION PIPELINE")
    print("="*80)
    
    # Pre-step: Split audio and annotation files
    print(f"Preprocessing: Splitting audio and annotations into chunks ({chunk_minutes} minutes)...")
    try:
        split_audio_and_annotations(base_dir=data_dir, chunk_minutes=chunk_minutes)
        print("Audio and annotation splitting completed.\n")

    except Exception as e:
        print(f"Error in audio/annotation splitting: {e}")
        return {"status": "error", "stage": "splitting", "error": str(e)}
    
    
    print(f"Attempting to delete files in subdirectories of: {data_dir}")
    
    try:
        # First try standard deletion
        wav_deleted, txt_deleted = delete_data_files_in_subdirectories(data_dir)
        
        # If no files deleted, try force delete
        if not wav_deleted and not txt_deleted:
            print("No files deleted. Attempting force deletion...")
            wav_deleted, txt_deleted = force_delete_files_in_subdirectories(data_dir)
    
    except Exception as e:
        print(f"Deletion failed: {e}")
        print("Attempting force deletion...")
        wav_deleted, txt_deleted = force_delete_files_in_subdirectories(data_dir)

    # Print final summary
    print("\nFinal Deletion Summary:")
    print(f"Total .wav files deleted: {len(wav_deleted)}")
    print(f"Total .txt files deleted: {len(txt_deleted)}")

    process_directory(base_dir=data_dir)
    print("Speaker Renumbering also done.\n")

    # Step 1: Prepare data and database
    print("\nStep 1: Preparing data...")
    step_start_time = datetime.now()
    
    try:
        database = prepare_data(data_dir)
        
        # Update results
        pipeline_results["steps"]["data_preparation"] = {
            "status": "success",
            "train_files": len(database._train),
            "dev_files": len(database._development),
            "test_files": len(database._test),
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
    except Exception as e:
        print(f"Error in data preparation: {e}")
        pipeline_results["steps"]["data_preparation"] = {
            "status": "error",
            "error": str(e),
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
        return pipeline_results
    
    # Step 2: Fine-tune the model
    print("\nStep 2: Fine-tuning the model...")
    step_start_time = datetime.now()

    try:
        # Use the enhanced version with AdamW and better regularization
        finetuned_model_path = finetune_model_emb(  # Changed to use the enhanced version
            data_dir=data_dir,
            model_output_dir=model_dir,
            batch_size=batch_size,
            learning_rate=learning_rate,
            num_epochs=num_epochs
        )
        
        # Update results
        pipeline_results["steps"]["model_training"] = {
            "status": "success",
            "model_path": finetuned_model_path,
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
    except Exception as e:
        print(f"Error in model fine-tuning: {e}")
        pipeline_results["steps"]["model_training"] = {
            "status": "error",
            "error": str(e),
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
        return pipeline_results

    # Step 3: Optimize pipeline parameters
    print("\nStep 3: Optimizing pipeline parameters with focus on reducing speaker confusion...")
    step_start_time = datetime.now()

    try:
        # Use the enhanced optimization that focuses on reducing confusion errors
        optimal_params = optimize_pipeline_parameters(  # Enhanced optimize_pipeline_parameters
            finetuned_model_path, 
            database, 
            optimization_dir,
            grid_search=grid_search
        )
        
        # Update results
        pipeline_results["steps"]["parameter_optimization"] = {
            "status": "success",
            "parameters": optimal_params,
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
    except Exception as e:
        print(f"Error in parameter optimization: {e}")
        pipeline_results["steps"]["parameter_optimization"] = {
            "status": "error",
            "error": str(e),
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
        return pipeline_results

    # Step 4: Create diarization pipeline
    print("\nStep 4: Creating diarization pipeline with improved embedding and clustering...")
    step_start_time = datetime.now()

    try:
        # Use the enhanced pipeline creation with improved embedding and clustering
        pipeline = create_diarization_pipeline_emb(finetuned_model_path, optimal_params)
        
        # Update results
        pipeline_results["steps"]["pipeline_creation"] = {
            "status": "success",
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
    except Exception as e:
        print(f"Error in pipeline creation: {e}")
        pipeline_results["steps"]["pipeline_creation"] = {
            "status": "error",
            "error": str(e),
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
        return pipeline_results

    # Step 5: Evaluate on test set
    print("\nStep 5: Evaluating on test set with detailed analysis...")
    step_start_time = datetime.now()
    evaluation_dir = os.path.join(results_dir, "evaluation")
    
    # Create preprocessed directory for audio files
    preprocessed_dir = os.path.join(results_dir, "preprocessed_audio")
    os.makedirs(preprocessed_dir, exist_ok=True)

    try:
        # Add preprocessed audio path for better evaluation
        evaluation_results = evaluate_model123_emb(
            pipeline, 
            database, 
            evaluation_output_dir=evaluation_dir,
            max_test_files=max_test_files,
            collar=0.25,  # Standard collar for fair comparison
            apply_preprocessing=True,  # Ensure preprocessing is applied
            preprocessing_output_dir=preprocessed_dir  # Save preprocessed files
        )
        
        # Generate embeddings visualization for all test files
        print("Generating embedding visualizations for test files...")
        
        # Process a subset of test files for embedding visualization
        visualization_files = list(database.test())
        if max_test_files:
            visualization_files = visualization_files[:max_test_files]
        
        # Select a few representative files for embedding visualization
        num_viz_files = min(5, len(visualization_files))
        for i, item in enumerate(visualization_files[:num_viz_files]):
            uri = item['uri']
            audio_path = item['audio']
            print(f"Creating embeddings visualization for {uri} ({i+1}/{num_viz_files})...")
            
            # Extract embeddings
            try:
                embeddings, labels = extract_speaker_embeddings(pipeline, audio_path)
                
                if len(embeddings) > 0:
                    # Create output directory
                    file_embeddings_dir = os.path.join(embeddings_dir, uri)
                    os.makedirs(file_embeddings_dir, exist_ok=True)
                    
                    # Create UMAP visualization
                    umap_file = os.path.join(file_embeddings_dir, f"{uri}_umap.png")
                    visualize_embeddings_umap(
                        embeddings, 
                        labels, 
                        umap_file,
                        title=f"Speaker Embeddings (UMAP) - {uri}"
                    )
                    
                    # Create PCA visualization for comparison
                    pca_file = os.path.join(file_embeddings_dir, f"{uri}_pca.png")
                    visualize_embeddings_pca(
                        embeddings, 
                        labels, 
                        pca_file,
                        title=f"Speaker Embeddings (PCA) - {uri}"
                    )
                    
                    print(f"  Embedding visualizations saved to {file_embeddings_dir}")
                else:
                    print(f"  No embeddings extracted for {uri}")
                    
            except Exception as viz_error:
                print(f"  Error creating visualization for {uri}: {viz_error}")
        
        # Update results
        pipeline_results["steps"]["model_evaluation"] = {
            "status": "success",
            "average_der": evaluation_results.get("average_der"),
            "error_components": evaluation_results.get("error_components"),
            "test_files": evaluation_results.get("test_files"),
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
    except Exception as e:
        print(f"Error in model evaluation: {e}")
        pipeline_results["steps"]["model_evaluation"] = {
            "status": "error",
            "error": str(e),
            "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
        }
        save_pipeline_results()
        return pipeline_results
    
    # Step 6: Process a specific test file if provided
    if test_file and os.path.exists(test_file):
        print(f"\nStep 6: Processing test file with enhanced visualizations: {test_file}")
        step_start_time = datetime.now()
        
        try:
            file_id = os.path.basename(test_file).split('.')[0]
            
            # Create output directory for this file
            file_output_dir = os.path.join(results_dir, file_id)
            os.makedirs(file_output_dir, exist_ok=True)
            
            # Create embeddings visualization directory
            file_embeddings_dir = os.path.join(file_output_dir, "embeddings")
            os.makedirs(file_embeddings_dir, exist_ok=True)
            
            # Run diarization with enhanced visualizations
            diarization_result, diarization_obj = process_new_audio123(
                pipeline, 
                test_file, 
                os.path.join(file_output_dir, f"{file_id}_diarization.json"),
                return_timeline=True,
                create_visualizations=True,
                visualization_dir=file_output_dir
            )
            
            # Export to different formats
            csv_file = os.path.join(file_output_dir, f"{file_id}_diarization.csv")
            export_to_csv(diarization_result, csv_file)
            
            rttm_file = os.path.join(file_output_dir, f"{file_id}_diarization.rttm")
            export_to_rttm(diarization_result, rttm_file, file_id=file_id)
            
            # Create advanced visualization with both timeline and embeddings
            timeline_file, embedding_file = visualize_diarization_with_embeddings(
                pipeline,
                test_file,
                file_embeddings_dir,
                base_filename=file_id
            )
            
            # Generate audio duration information
            audio_info = get_torchaudio_info(test_file)
            audio_duration = None
            if audio_info is not None:
                audio_duration = audio_info.num_frames / audio_info.sample_rate
            
            pipeline_results["steps"]["test_file_processing"] = {
                "status": "success",
                "file_id": file_id,
                "output_dir": file_output_dir,
                "num_speakers": len(set(segment["speaker"] for segment in diarization_result)),
                "num_segments": len(diarization_result),
                "audio_duration": audio_duration,
                "visualizations": {
                    "timeline": timeline_file,
                    "embeddings": embedding_file
                },
                "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
            }
            save_pipeline_results()
            
            print(f"Test file processing completed. Results saved to {file_output_dir}")
        except Exception as e:
            print(f"Error processing test file: {e}")
            pipeline_results["steps"]["test_file_processing"] = {
                "status": "error",
                "error": str(e),
                "elapsed_seconds": (datetime.now() - step_start_time).total_seconds()
            }
            save_pipeline_results()
    
    # Calculate total pipeline time
    pipeline_end_time = datetime.now()
    total_time = (pipeline_end_time - pipeline_start_time).total_seconds()
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    print("\nSpeaker Diarization Pipeline completed!")
    print(f"Total execution time: {int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}")
    print(f"All results saved to {results_dir}")
    
    # Final results update
    pipeline_results["total_elapsed_seconds"] = total_time
    pipeline_results["total_elapsed_formatted"] = f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}"
    save_pipeline_results()
    
    return {
        "pipeline": pipeline,
        "database": database,
        "evaluation": evaluation_results,
        "model_dir": model_dir,
        "results_dir": results_dir,
        "pipeline_results": pipeline_results
    }