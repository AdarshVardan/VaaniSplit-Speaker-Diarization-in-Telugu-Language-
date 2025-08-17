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

def preprocess_audio(audio_file, output_file=None, highpass_cutoff=80, lowpass_cutoff=3400, 
                    oversubtraction_factor=1.5, chunk_size_seconds=20):
    """
    Advanced audio preprocessing pipeline that handles background music and noise,
    with chunk-based processing to reduce memory usage
    
    Args:
        audio_file: Path to input audio file
        output_file: Path to save processed audio (if None, doesn't save)
        highpass_cutoff: Cutoff frequency for highpass filter
        lowpass_cutoff: Cutoff frequency for lowpass filter
        oversubtraction_factor: Factor for spectral subtraction (higher = more aggressive)
        chunk_size_seconds: Size of audio chunks to process (smaller = less memory)
        
    Returns:
        str: Path to processed audio file or None if not saved
    """
    # Validate input file
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"Audio file not found: {audio_file}")
        
    # Check if output audio file already exists
    if output_file and os.path.exists(output_file):
        print(f"Preprocessed audio file already exists: {output_file}")
        return output_file
    
    try:
        # Get audio info
        import soundfile as sf
        info = sf.info(audio_file)
        total_samples = info.frames
        sr = info.samplerate
        channels = info.channels
        total_duration = info.duration
        
        print(f"Processing audio file: {audio_file} (duration: {total_duration:.2f}s, sample rate: {sr}Hz, channels: {channels})")
        
        # Create a temporary directory for chunks
        import tempfile
        temp_dir = tempfile.mkdtemp()
        processed_chunks = []
        
        # Process in chunks
        chunk_samples = int(chunk_size_seconds * sr)
        num_chunks = int(np.ceil(total_samples / chunk_samples))
        
        print(f"Processing in {num_chunks} chunks of {chunk_size_seconds}s each")
        
        # Process first chunk to estimate noise profile
        first_chunk, first_sr = librosa.load(audio_file, sr=16000, mono=True, 
                                            offset=0, duration=min(5, total_duration))
        
        # Estimate noise from first chunk (assuming first 1 second is noise)
        noise_samples = min(16000, len(first_chunk) // 4)  # Use 1/4 of the first chunk or 1 second
        noise_sample = first_chunk[:noise_samples]
        
        # Compute noise spectrum to use for all chunks
        n_fft = 1024  # Smaller FFT window to reduce memory
        noise_spec = np.mean(np.abs(librosa.stft(noise_sample, n_fft=n_fft))**2, axis=1)
        
        # Set up filters
        from scipy.signal import butter, filtfilt
        
        def butter_highpass(cutoff, fs, order=5):
            nyq = 0.5 * fs
            normal_cutoff = cutoff / nyq
            b, a = butter(order, normal_cutoff, btype='high', analog=False)
            return b, a
        
        def apply_highpass_filter(data, cutoff, fs, order=5):
            b, a = butter_highpass(cutoff, fs, order=order)
            y_filtered = filtfilt(b, a, data)
            return y_filtered
        
        def butter_lowpass(cutoff, fs, order=5):
            nyq = 0.5 * fs
            normal_cutoff = cutoff / nyq
            b, a = butter(order, normal_cutoff, btype='low', analog=False)
            return b, a
        
        def apply_lowpass_filter(data, cutoff, fs, order=5):
            b, a = butter_lowpass(cutoff, fs, order=order)
            y_filtered = filtfilt(b, a, data)
            return y_filtered
        
        # Process each chunk
        for chunk_idx in range(num_chunks):
            chunk_start_time = chunk_idx * chunk_size_seconds
            chunk_duration = min(chunk_size_seconds, total_duration - chunk_start_time)
            
            print(f"Processing chunk {chunk_idx+1}/{num_chunks} (time: {chunk_start_time:.1f}s to {chunk_start_time + chunk_duration:.1f}s)")
            
            # Load chunk (always convert to mono to reduce memory)
            chunk, sr = librosa.load(audio_file, sr=16000, mono=True, 
                                   offset=chunk_start_time, duration=chunk_duration)
            
            # 1. Apply high-pass filter
            y_highpass = apply_highpass_filter(chunk, cutoff=highpass_cutoff, fs=sr)
            
            # 2. Apply low-pass filter
            y_bandpass = apply_lowpass_filter(y_highpass, cutoff=lowpass_cutoff, fs=sr)
            
            # 3. Apply spectral subtraction with smaller FFT windows
            D = librosa.stft(y_bandpass, n_fft=n_fft)
            D_spec = np.abs(D)**2
            
            # Apply spectral subtraction
            D_spec_sub = np.maximum(D_spec - oversubtraction_factor * noise_spec[:, np.newaxis], 0)
            
            # Reconstruct signal
            D_sub = np.sqrt(D_spec_sub) * np.exp(1j * np.angle(D))
            y_enhanced = librosa.istft(D_sub, length=len(y_bandpass))
            
            # 4. Apply normalization
            y_norm = librosa.util.normalize(y_enhanced)
            
            # Save processed chunk
            chunk_file = os.path.join(temp_dir, f"chunk_{chunk_idx:04d}.wav")
            sf.write(chunk_file, y_norm, sr)
            processed_chunks.append(chunk_file)
        
        # Concatenate chunks if output file is specified
        if output_file:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            
            # Use soundfile to concatenate chunks
            print(f"Concatenating {len(processed_chunks)} processed chunks...")
            
            # Read all processed chunks
            concat_data = []
            for chunk_file in processed_chunks:
                chunk_data, _ = sf.read(chunk_file)
                concat_data.append(chunk_data)
            
            # Concatenate
            full_audio = np.concatenate(concat_data)
            
            # Write final file
            sf.write(output_file, full_audio, sr)
            print(f"Preprocessed audio saved to: {output_file}")
        
        # Clean up temporary files
        import shutil
        try:
            shutil.rmtree(temp_dir)
            print(f"Cleaned up temporary files in {temp_dir}")
        except Exception as e:
            print(f"Warning: Could not clean up temporary directory {temp_dir}: {e}")
        
        return output_file
        
    except MemoryError:
        print(f"Memory error processing {audio_file}. Try reducing chunk_size_seconds (currently {chunk_size_seconds}s).")
        return None
    except Exception as e:
        print(f"Error preprocessing audio {audio_file}: {str(e)}")
        return None