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

def export_to_csv(diarization_result, output_file):
    """
    Export diarization results to CSV format
    
    Args:
        diarization_result: List of diarization segments
        output_file: Path to save CSV file
        
    Returns:
        DataFrame: Pandas DataFrame of diarization results
    """
    if not diarization_result:
        print("Warning: Empty diarization result. Creating empty CSV.")
        df = pd.DataFrame(columns=["speaker", "start", "end", "duration"])
    else:
        df = pd.DataFrame(diarization_result)
        
        # Add formatted time columns
        def format_time(seconds):
            """Convert seconds to HH:MM:SS.mmm format"""
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            seconds = seconds % 60
            return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"
        
        df["start_time"] = df["start"].apply(format_time)
        df["end_time"] = df["end"].apply(format_time)
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Export to CSV
    df.to_csv(output_file, index=False)
    print(f"Exported diarization results to {output_file}")
    
    return df

def export_to_rttm(diarization_result, output_file, file_id="audio"):
    """
    Export diarization results to RTTM format
    
    Args:
        diarization_result: List of diarization segments
        output_file: Path to save RTTM file
        file_id: File identifier for RTTM format
        
    Returns:
        str: Path to saved RTTM file
    """
    if not diarization_result:
        print("Warning: Empty diarization result. Creating empty RTTM file.")
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Write RTTM file
    with open(output_file, 'w') as f:
        for segment in diarization_result:
            # RTTM format: Type File Channel Start Duration Speaker Type Score
            rttm_line = f"SPEAKER {file_id} 1 {segment['start']:.3f} {segment['duration']:.3f} <NA> <NA> {segment['speaker']} <NA> <NA>"
            f.write(rttm_line + '\n')
    
    print(f"Exported diarization results to RTTM format: {output_file}")
    return output_file