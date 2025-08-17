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

def get_torchaudio_info(file_path, backend=None):
    """
    Get audio info using torchaudio with robust error handling
    
    Args:
        file_path: Path to audio file or dict with 'audio' key
        backend: Audio backend to use ('soundfile' or 'sox_io')
        
    Returns:
        AudioMetaData object or None if failed
    """
    try:
        # Handle dict input
        if isinstance(file_path, dict) and "audio" in file_path:
            file_path = file_path["audio"]
            
        # Validate file existence
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        
        # If backend not specified, try available backends in order
        if backend is None:
            backends = torchaudio.list_audio_backends()
            if len(backends) == 0:
                raise RuntimeError("No audio backends available in torchaudio")
            backend = "soundfile" if "soundfile" in backends else backends[0]
        
        # Get audio info
        info = torchaudio.info(file_path, backend=backend)
        
        # Validate info object has expected attributes
        if not hasattr(info, 'sample_rate') or not hasattr(info, 'num_frames'):
            raise ValueError(f"Invalid audio info returned for {file_path}")
            
        return info
        
    except Exception as e:
        print(f"Error getting audio info for {file_path}: {str(e)}")
        # Try alternative backend if first one failed
        if backend == "soundfile":
            try:
                return torchaudio.info(file_path, backend="sox_io")
            except:
                pass
        elif backend == "sox_io":
            try:
                return torchaudio.info(file_path, backend="soundfile")
            except:
                pass
        return None