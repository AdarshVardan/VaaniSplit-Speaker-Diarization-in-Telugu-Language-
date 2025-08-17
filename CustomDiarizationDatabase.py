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

class CustomDiarizationDatabase(SpeakerDiarizationProtocol):
    """
    Custom database implementation for PyAnnote with improved error handling and performance
    """
    def __init__(self, data_dir):
        super().__init__()
        self.data_dir = data_dir
        self.name = "custom_diarization_dataset"
        
        # Cache for speakers to avoid reloading RTTMs
        self._speakers_cache = None
        
        # Initialize with empty data first
        self._train = []
        self._development = []
        self._test = []
        
        # Then load data for each split
        self._train = self._find_files(os.path.join(data_dir, 'train'))
        self._development = self._find_files(os.path.join(data_dir, 'dev'))
        self._test = self._find_files(os.path.join(data_dir, 'test'))
        
        # Fix the preprocessors - this is important
        backends = torchaudio.list_audio_backends()
        backend = "soundfile" if "soundfile" in backends else backends[0]
        self.preprocessors = {
            "audio": get_torchaudio_info,
            "torchaudio.info": partial(get_torchaudio_info, backend=backend)
        }
    
    def _find_files(self, directory):
        """
        Find all RTTM files in the directory with improved error handling
        
        Args:
            directory: Path to the directory containing rttm and audio folders
            
        Returns:
            list: List of dictionaries with file information
        """
        if not os.path.exists(directory):
            print(f"Directory does not exist: {directory}")
            return []
        
        rttm_files = []
        rttm_dir = os.path.join(directory, 'rttm')
        audio_dir = os.path.join(directory, 'audio')
        
        if not os.path.exists(rttm_dir):
            print(f"RTTM directory does not exist: {rttm_dir}")
            return []
            
        if not os.path.exists(audio_dir):
            print(f"Audio directory does not exist: {audio_dir}")
            return []
        
        try:
            # Get list of all RTTM files
            for file in os.listdir(rttm_dir):
                if file.endswith('.rttm'):
                    rttm_path = os.path.join(rttm_dir, file)
                    audio_path = os.path.join(audio_dir, file.replace('.rttm', '.wav'))
                    
                    if os.path.exists(audio_path):
                        try:
                            # Verify the audio file can be read
                            audio_info = get_torchaudio_info(audio_path)
                            if audio_info is None:
                                print(f"Warning: Could not get audio info for {audio_path}")
                                continue
                            
                            # Verify the RTTM file can be read
                            with open(rttm_path, 'r') as f:
                                lines = f.readlines()
                                if len(lines) == 0:
                                    print(f"Warning: RTTM file is empty: {rttm_path}")
                                    continue
                            
                            rttm_files.append({
                                'uri': file.replace('.rttm', ''),
                                'rttm_path': rttm_path,
                                'audio_path': audio_path,
                                'audio_info': audio_info  # Cache audio info
                            })
                        except Exception as e:
                            print(f"Error processing file {file}: {str(e)}")
                    else:
                        print(f"Audio file not found for RTTM: {file}")
            
            print(f"Found {len(rttm_files)} valid files in {directory}")
            if len(rttm_files) == 0:
                print("WARNING: No valid files found! Training will likely fail.")
                
            return rttm_files
            
        except Exception as e:
            print(f"Error finding files in {directory}: {str(e)}")
            return []
    
    def train(self):
        """Generator for training data - required by Protocol interface"""
        for item in self._train:
            yield self._create_file_dict(item)
    
    def development(self):
        """Generator for validation data - required by Protocol interface"""
        for item in self._development:
            yield self._create_file_dict(item)
    
    def test(self):
        """Generator for test data - required by Protocol interface"""
        for item in self._test:
            yield self._create_file_dict(item)
    
    def _create_file_dict(self, item):
        """
        Create a dictionary with expected PyAnnote format
        
        Args:
            item: Dictionary with file information
            
        Returns:
            dict: Dictionary with PyAnnote format
        """
        # Get audio duration from cached audio_info or torchaudio
        try:
            if 'audio_info' in item and item['audio_info'] is not None:
                info = item['audio_info']
            else:
                info = get_torchaudio_info(item['audio_path'])
                
            if info is None:
                # Fallback to a default duration if we can't determine
                print(f"Warning: Using default duration for {item['audio_path']}")
                duration = 3600
            else:
                duration = info.num_frames / info.sample_rate
                
        except Exception as e:
            print(f"Error getting audio duration for {item['audio_path']}: {e}")
            duration = 3600  # Default to a large value if we can't determine
        
        file_dict = {
            'uri': item['uri'],
            'database': self.name,
            'audio': item['audio_path'],
            'annotation': self._load_rttm(item['rttm_path']),
            'scope': 'file',
            'annotated': Timeline([Segment(0, duration)]),  # Use actual audio duration
        }
        
        # Add audio info directly to avoid the preprocessor issue
        if 'audio_info' in item and item['audio_info'] is not None:
            file_dict['torchaudio.info'] = item['audio_info']
        else:
            try:
                file_dict['torchaudio.info'] = info
            except Exception as e:
                print(f"Error getting audio info for {item['audio_path']}: {e}")
        
        return file_dict
    
    def _load_rttm(self, rttm_path):
        """
        Load RTTM file into PyAnnote Annotation format
        
        Args:
            rttm_path: Path to RTTM file
            
        Returns:
            Annotation: PyAnnote Annotation object
        """
        annotation = Annotation()
        
        try:
            with open(rttm_path, 'r') as f:
                for line in f:
                    if line.startswith('SPEAKER'):
                        parts = line.strip().split()
                        if len(parts) < 8:
                            print(f"Warning: Invalid RTTM line format in {rttm_path}: {line}")
                            continue
                            
                        try:
                            start_time = float(parts[3])
                            duration = float(parts[4])
                            speaker = parts[7]
                            
                            segment = Segment(start_time, start_time + duration)
                            annotation[segment] = speaker
                        except (ValueError, IndexError) as e:
                            print(f"Error parsing RTTM line in {rttm_path}: {line}, Error: {e}")
        except Exception as e:
            print(f"Error loading RTTM file {rttm_path}: {e}")
        
        return annotation
    
    # Implement these methods required by the Protocol interface
    def classes(self):
        """
        Return a list of all speaker IDs with caching for performance
        
        Returns:
            list: List of speaker IDs
        """
        # Use cached speakers if available
        if self._speakers_cache is not None:
            return self._speakers_cache
            
        speakers = set()
        for subset in [self._train, self._development, self._test]:
            for item in subset:
                annotation = self._load_rttm(item['rttm_path'])
                speakers.update(annotation.labels())
                
        self._speakers_cache = sorted(list(speakers))
        return self._speakers_cache
    
    def stats(self):
        """
        Return statistics about the dataset
        
        Returns:
            dict: Statistics about the dataset
        """
        n_files = len(self._train) + len(self._development) + len(self._test)
        
        # Calculate total duration
        total_duration = 0
        for subset in [self._train, self._development, self._test]:
            for item in subset:
                try:
                    if 'audio_info' in item and item['audio_info'] is not None:
                        info = item['audio_info']
                    else:
                        info = get_torchaudio_info(item['audio_path'])
                        
                    if info is not None:
                        total_duration += info.num_frames / info.sample_rate
                except:
                    pass
        
        return {
            "n_files": n_files,
            "n_speakers": len(self.classes()),
            "train_files": len(self._train),
            "dev_files": len(self._development),
            "test_files": len(self._test),
            "total_duration_seconds": total_duration,
            "total_duration_formatted": f"{int(total_duration//3600)}h {int((total_duration%3600)//60)}m {int(total_duration%60)}s"
        }