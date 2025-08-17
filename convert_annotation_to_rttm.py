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

def convert_annotation_to_rttm(annotation_file, output_rttm):
    """
    Convert your custom annotation format to RTTM format
    
    Example input format:
    default    speaker1
    TC    00:01:40.011 - 00:01:41.792
    SD    (1.05)
    
    Returns:
        str: Path to the created RTTM file
    """
    # Validate input file exists
    if not os.path.exists(annotation_file):
        raise FileNotFoundError(f"Annotation file not found: {annotation_file}")
        
    # Check if output RTTM file already exists
    if os.path.exists(output_rttm):
        print(f"RTTM file already exists: {output_rttm}")
        return output_rttm
    
    try:    
        with open(annotation_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        rttm_lines = []
        file_id = os.path.basename(annotation_file).replace('.txt', '')
        
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if line.startswith('default') and 'speaker' in line:
                # Extract speaker ID more robustly
                speaker_parts = line.split()
                speaker_id = next((part for part in speaker_parts if 'speaker' in part), None)
                
                if not speaker_id:
                    i += 1
                    continue
                
                # Get timestamp from next line
                i += 1
                if i < len(lines) and 'TC' in lines[i]:
                    tc_line = lines[i].strip()
                    
                    # Use regex to extract timestamps more reliably
                    import re
                    # Improved regex to handle various formats and potential errors
                    timestamps = re.findall(r'(\d{2}:\d{2}:\d{2}\.\d{3})', tc_line)
                    
                    if len(timestamps) >= 2:
                        start_time_str = timestamps[0]
                        end_time_str = timestamps[1]
                        
                        # Convert time format HH:MM:SS.mmm to seconds with error handling
                        def time_to_seconds(time_str):
                            try:
                                time_str = time_str.strip()
                                h, m, s = time_str.split(':')
                                return int(h) * 3600 + int(m) * 60 + float(s)
                            except (ValueError, TypeError) as e:
                                print(f"Error parsing time {time_str}: {e}")
                                return 0
                        
                        start_time = time_to_seconds(start_time_str)
                        end_time = time_to_seconds(end_time_str)
                        
                        # Validate timestamps
                        if end_time <= start_time:
                            print(f"Warning: Invalid time range in {annotation_file}: end time <= start time")
                            i += 1
                            continue
                            
                        duration = end_time - start_time
                        
                        # RTTM format: Type File Channel Start Duration Speaker Type Score
                        rttm_line = f"SPEAKER {file_id} 1 {start_time:.3f} {duration:.3f} <NA> <NA> {speaker_id} <NA> <NA>"
                        rttm_lines.append(rttm_line)
                    else:
                        print(f"Warning: Couldn't parse time range correctly in file {annotation_file}: {tc_line}")
            i += 1
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(output_rttm), exist_ok=True)
        
        # Check if we have any valid RTTM lines
        if not rttm_lines:
            print(f"Warning: No valid speaker segments found in {annotation_file}")
            
        # Write output
        with open(output_rttm, 'w', encoding='utf-8') as f:
            for line in rttm_lines:
                f.write(line + '\n')
        
        print(f"Successfully converted {annotation_file} to RTTM format: {output_rttm}")
        return output_rttm
        
    except Exception as e:
        print(f"Error converting {annotation_file} to RTTM: {str(e)}")
        return None