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
def create_diarization_pipeline(model_path, optimal_params):
    """
    Create a speaker diarization pipeline with the fine-tuned model and optimized parameters
    
    Args:
        model_path: Path to the fine-tuned model
        optimal_params: Dictionary of optimal parameters
        
    Returns:
        Pipeline: PyAnnote diarization pipeline
    """
    from pyannote.audio.pipelines import SpeakerDiarization
    from pyannote.audio import Pipeline
    
    # Get auth token from environment
    auth_token = os.environ.get("HF_TOKEN", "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")
    
    # Load pretrained pipeline to get embedding and clustering components
    pretrained_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization@2.1",
        use_auth_token=auth_token
    )
    
    # Create pipeline with fine-tuned model and pretrained components
    pipeline = SpeakerDiarization(
        segmentation=model_path,
        embedding=pretrained_pipeline.embedding,
        embedding_exclude_overlap=pretrained_pipeline.embedding_exclude_overlap,
        clustering=pretrained_pipeline.klustering,
    )
    
    # Instantiate with optimized parameters
    pipeline.instantiate({
        "segmentation": {
            "threshold": optimal_params['segmentation']['threshold'],
            "min_duration_off": optimal_params['segmentation']['min_duration_off'],
        },
        "clustering": {
            "method": optimal_params['clustering']['method'],
            "min_cluster_size": optimal_params['clustering']['min_cluster_size'],
            "threshold": optimal_params['clustering']['threshold'],
        },
    })
    
    print("Successfully created and instantiated diarization pipeline")
    print("Parameters:")
    print(f"  - segmentation.threshold: {optimal_params['segmentation']['threshold']}")
    print(f"  - segmentation.min_duration_off: {optimal_params['segmentation']['min_duration_off']}")
    print(f"  - clustering.method: {optimal_params['clustering']['method']}")
    print(f"  - clustering.min_cluster_size: {optimal_params['clustering']['min_cluster_size']}")
    print(f"  - clustering.threshold: {optimal_params['clustering']['threshold']}")
    
    return pipeline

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
def create_diarization_pipeline_emb(model_path, optimal_params):
    """
    Create a speaker diarization pipeline with the fine-tuned model and optimized parameters
    
    Args:
        model_path: Path to the fine-tuned model
        optimal_params: Dictionary of optimal parameters
        
    Returns:
        Pipeline: PyAnnote diarization pipeline
    """
    from pyannote.audio.pipelines import SpeakerDiarization
    from pyannote.audio import Pipeline
    
    # Get auth token from environment
    auth_token = os.environ.get("HF_TOKEN", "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")
    
    # Load pretrained pipeline to get embedding and clustering components
    pretrained_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization@2.1",
        use_auth_token=auth_token
    )
    
    # Create pipeline with fine-tuned model and pretrained components
    pipeline = SpeakerDiarization(
        segmentation=model_path,
        embedding=pretrained_pipeline.embedding,
        embedding_exclude_overlap=pretrained_pipeline.embedding_exclude_overlap,
        clustering=pretrained_pipeline.klustering,
    )
    
    # Instantiate with optimized parameters
    pipeline.instantiate({
        "segmentation": {
            "threshold": optimal_params['segmentation']['threshold'],
            "min_duration_off": optimal_params['segmentation']['min_duration_off'],
        },
        "clustering": {
            "method": optimal_params['clustering']['method'],
            "min_cluster_size": optimal_params['clustering']['min_cluster_size'],
            "threshold": optimal_params['clustering']['threshold'],
        },
    })
    
    print("Successfully created and instantiated diarization pipeline")
    print("Parameters:")
    print(f"  - segmentation.threshold: {optimal_params['segmentation']['threshold']}")
    print(f"  - segmentation.min_duration_off: {optimal_params['segmentation']['min_duration_off']}")
    print(f"  - clustering.method: {optimal_params['clustering']['method']}")
    print(f"  - clustering.min_cluster_size: {optimal_params['clustering']['min_cluster_size']}")
    print(f"  - clustering.threshold: {optimal_params['clustering']['threshold']}")
    
    return pipeline