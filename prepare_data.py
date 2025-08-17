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

from CustomDiarizationDatabase import CustomDiarizationDatabase
from convert_annotation_to_rttm import convert_annotation_to_rttm
from preprocess_audio import preprocess_audio
from get_torchaudio_info import get_torchaudio_info

def prepare_data(data_dir, max_files_per_batch=10):
    """
    Prepare dataset for training: convert annotations to RTTM and preprocess audio
    
    Args:
        data_dir: Directory containing the data
        max_files_per_batch: Maximum number of files to process in one batch
        
    Returns:
        CustomDiarizationDatabase: Database object
    """
    # Create directory structure
    for split in ['train', 'dev', 'test']:
        os.makedirs(os.path.join(data_dir, split, 'audio'), exist_ok=True)
        os.makedirs(os.path.join(data_dir, split, 'rttm'), exist_ok=True)
    
    # Process each split
    for split in ['train', 'dev', 'test']:
        split_dir = os.path.join(data_dir, split)
        
        # Get all annotation files
        try:
            annotation_files = [f for f in os.listdir(split_dir) 
                              if f.endswith('.txt') and os.path.isfile(os.path.join(split_dir, f))]
        except Exception as e:
            print(f"Error accessing directory {split_dir}: {e}")
            annotation_files = []
        
        print(f"Found {len(annotation_files)} annotation files in {split_dir}")
        
        # Process files in batches to avoid memory issues
        for i in range(0, len(annotation_files), max_files_per_batch):
            batch_files = annotation_files[i:i+max_files_per_batch]
            print(f"Processing batch {i//max_files_per_batch + 1}/{(len(annotation_files)-1)//max_files_per_batch + 1} ({len(batch_files)} files)")
            
            for annotation_file in batch_files:
                # Get file paths
                annotation_path = os.path.join(split_dir, annotation_file)
                rttm_output = os.path.join(split_dir, 'rttm', annotation_file.replace('.txt', '.rttm'))
                audio_input = os.path.join(split_dir, annotation_file.replace('.txt', '.wav'))
                audio_output = os.path.join(split_dir, 'audio', annotation_file.replace('.txt', '.wav'))
                
                # Check if audio file exists
                if not os.path.exists(audio_input):
                    print(f"Warning: Audio file not found for {annotation_file}")
                    continue
                
                # Convert annotation to RTTM if needed
                if not os.path.exists(rttm_output):
                    rttm_file = convert_annotation_to_rttm(annotation_path, rttm_output)
                    if rttm_file is None:
                        print(f"Error: Failed to convert {annotation_file} to RTTM")
                        continue
                else:
                    print(f"Using existing RTTM file: {rttm_output}")
                
                # Preprocess audio if needed
                if not os.path.exists(audio_output):
                    processed_audio = preprocess_audio(audio_input, audio_output)
                    if processed_audio is None:
                        print(f"Error: Failed to preprocess audio for {annotation_file}")
                        continue
                    else:
                        print(f"Processed audio file: {audio_output}")
                else:
                    print(f"Using existing processed audio file: {audio_output}")
    
    # Create and return the database
    try:
        database = CustomDiarizationDatabase(data_dir)
        
        # Print some stats
        stats = database.stats()
        print(f"Database contains: {stats['train_files']} training files, " 
              f"{stats['dev_files']} development files, "
              f"{stats['test_files']} test files, "
              f"{stats['n_speakers']} speakers total")
        print(f"Total audio duration: {stats['total_duration_formatted']}")
        
        return database
    except Exception as e:
        print(f"Error creating database: {e}")
        raise