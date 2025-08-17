import os
import numpy as np
import torch
import yaml
import json
import time
from datetime import datetime
from pyannote.audio import Pipeline
from pyannote.audio.pipelines import SpeakerDiarization
from pyannote.pipeline import Optimizer
from pyannote.metrics.diarization import DiarizationErrorRate

def optimize_pipeline_parameters(model_path, database, optimization_dir, grid_search=False):
    """
    Optimize segmentation and clustering thresholds using the development set
    
    Args:
        model_path: Path to the fine-tuned model
        database: Database object
        optimization_dir: Directory to save optimization results
        grid_search: Whether to perform full grid search or limited search
        
    Returns:
        dict: Optimal parameters
    """
    # Start timing
    start_time = time.time()
    
    # Create directory if it doesn't exist
    os.makedirs(optimization_dir, exist_ok=True)
    
    # Check if optimization results already exist
    optimization_file = os.path.join(optimization_dir, "optimal_params.json")
    if os.path.exists(optimization_file):
        print(f"Loading existing optimization results from {optimization_file}")
        try:
            with open(optimization_file, 'r') as f:
                optimal_params = json.load(f)
            return optimal_params
        except Exception as e:
            print(f"Error loading optimization results: {e}")
    
    # Get auth token
    auth_token = os.environ.get("HF_TOKEN", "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")
    
    print("\nStep 1: Optimizing segmentation threshold...")
    
    # First optimize segmentation threshold with oracle clustering
    pipeline = SpeakerDiarization(
        segmentation=model_path,
        clustering="OracleClustering"
    )
    
    # Force min_duration_off to 0.0 as suggested in the technical report
    pipeline.freeze({"segmentation": {"min_duration_off": 0.0}})
    
    # Create optimizer
    optimizer = Optimizer(pipeline)
    
    # Get development set
    dev_set = list(database.development())
    
    # Create metric for evaluation
    metric = DiarizationErrorRate()
    
    # Optimize segmentation threshold
    iterations = optimizer.tune_iter(dev_set, show_progress=False)
    
    best_loss = 1.0
    best_segmentation_threshold = None
    
    for i, iteration in enumerate(iterations):
        # Track best segmentation threshold
        current_threshold = iteration['params']['segmentation']['threshold']
        print(f"Best segmentation threshold so far: {current_threshold}")
        
        # Break after 20 iterations as in the original code
        if i >= 40:
            break
    
    # Get the best segmentation threshold
    best_segmentation_threshold = optimizer.best_params["segmentation"]["threshold"]
    print(f"Final best segmentation threshold: {best_segmentation_threshold}")
    
    # Load pretrained pipeline to get embedding and clustering
    pretrained_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization@2.1",
        use_auth_token=auth_token
    )
    
    print("\nStep 2: Optimizing clustering threshold...")
    
    # Create pipeline with fine-tuned model and pretrained embedding/clustering
    pipeline = SpeakerDiarization(
        segmentation=model_path,
        embedding=pretrained_pipeline.embedding,
        embedding_exclude_overlap=pretrained_pipeline.embedding_exclude_overlap,
        clustering=pretrained_pipeline.klustering,
    )
    
    # Freeze optimized segmentation threshold and other parameters
    pipeline.freeze({
        "segmentation": {
            "threshold": best_segmentation_threshold,
            "min_duration_off": 0.0,
        },
        "clustering": { 
            "method": "centroid",
            "min_cluster_size": 15,
        },
    })
    
    # Create optimizer
    optimizer = Optimizer(pipeline)
    
    # Optimize clustering threshold
    iterations = optimizer.tune_iter(dev_set, show_progress=False)
    
    best_loss = 1.0
    best_clustering_threshold = None
    
    for i, iteration in enumerate(iterations):
        # Track best clustering threshold
        current_threshold = iteration['params']['clustering']['threshold']
        print(f"Best clustering threshold so far: {current_threshold}")
        
        # Break after 20 iterations as in the original code
        if i >= 40:
            break
    
    # Get the best clustering threshold
    best_clustering_threshold = optimizer.best_params['clustering']['threshold']
    print(f"Final best clustering threshold: {best_clustering_threshold}")
    
    # Create final fine-tuned pipeline
    finetuned_pipeline = SpeakerDiarization(
        segmentation=model_path,
        embedding=pretrained_pipeline.embedding,
        embedding_exclude_overlap=pretrained_pipeline.embedding_exclude_overlap,
        clustering=pretrained_pipeline.klustering,
    )
    
    # Instantiate pipeline with optimized parameters
    finetuned_pipeline.instantiate({
        "segmentation": {
            "threshold": best_segmentation_threshold,
            "min_duration_off": 0.0,
        },
        "clustering": {
            "method": "centroid",
            "min_cluster_size": 15,
            "threshold": best_clustering_threshold,
        },
    })
    
    # Evaluate performance (similar to original code)
    metric = DiarizationErrorRate()
    for file in database.test():
        # Apply fine-tuned pipeline
        file["finetuned pipeline"] = finetuned_pipeline(file)
        
        # Evaluate performance
        metric(file["annotation"], file["finetuned pipeline"], uem=file["annotated"])
    
    # Print overall performance
    print(f"The finetuned pipeline reaches a Diarization Error Rate (DER) of {100 * abs(metric):.1f}%")
    
    # Save optimal parameters
    optimal_params = {
        "segmentation": {
            "threshold": best_segmentation_threshold,
            "min_duration_off": 0.0,
        },
        "clustering": {
            "method": "centroid",
            "min_cluster_size": 15,
            "threshold": best_clustering_threshold
        }
    }
    
    with open(optimization_file, 'w') as f:
        json.dump(optimal_params, f, indent=2)
    
    print(f"Optimization completed and saved to {optimization_file}")
    return optimal_params

import os
import numpy as np
import torch
import yaml
import json
import time
from datetime import datetime
from pyannote.audio import Pipeline
from pyannote.audio.pipelines import SpeakerDiarization
from pyannote.pipeline import Optimizer
from pyannote.metrics.diarization import DiarizationErrorRate

def optimize_pipeline_parameters_emb(model_path, database, optimization_dir, grid_search=False):
    """
    Optimize segmentation and clustering thresholds using the development set
    
    Args:
        model_path: Path to the fine-tuned model
        database: Database object
        optimization_dir: Directory to save optimization results
        grid_search: Whether to perform full grid search or limited search
        
    Returns:
        dict: Optimal parameters
    """
    # Start timing
    start_time = time.time()
    
    # Create directory if it doesn't exist
    os.makedirs(optimization_dir, exist_ok=True)
    
    # Check if optimization results already exist
    optimization_file = os.path.join(optimization_dir, "optimal_params.json")
    if os.path.exists(optimization_file):
        print(f"Loading existing optimization results from {optimization_file}")
        try:
            with open(optimization_file, 'r') as f:
                optimal_params = json.load(f)
            return optimal_params
        except Exception as e:
            print(f"Error loading optimization results: {e}")
    
    # Get auth token
    auth_token = os.environ.get("HF_TOKEN", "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")
    
    print("\nStep 1: Optimizing segmentation threshold...")
    
    # First optimize segmentation threshold with oracle clustering
    pipeline = SpeakerDiarization(
        segmentation=model_path,
        clustering="AgglomerativeClustering"
    )
    
    # Force min_duration_off to 0.0 as suggested in the technical report
    pipeline.freeze({"segmentation": {"min_duration_off": 0.0}})
    
    # Create optimizer
    optimizer = Optimizer(pipeline)
    
    # Get development set
    dev_set = list(database.development())
    
    # Create metric for evaluation
    metric = DiarizationErrorRate()
    
    # Optimize segmentation threshold
    iterations = optimizer.tune_iter(dev_set, show_progress=False)
    
    best_loss = 1.0
    best_segmentation_threshold = None
    
    for i, iteration in enumerate(iterations):
        # Track best segmentation threshold
        current_threshold = iteration['params']['segmentation']['threshold']
        print(f"Best segmentation threshold so far: {current_threshold}")
        
        # Break after 20 iterations as in the original code
        if i >= 40:
            break
    
    # Get the best segmentation threshold
    best_segmentation_threshold = optimizer.best_params["segmentation"]["threshold"]
    print(f"Final best segmentation threshold: {best_segmentation_threshold}")
    
    # Load pretrained pipeline to get embedding and clustering
    pretrained_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization@2.1",
        use_auth_token=auth_token
    )
    
    print("\nStep 2: Optimizing clustering threshold...")
    
    # Create pipeline with fine-tuned model and pretrained embedding/clustering
    pipeline = SpeakerDiarization(
        segmentation=model_path,
        embedding=pretrained_pipeline.embedding,
        embedding_exclude_overlap=pretrained_pipeline.embedding_exclude_overlap,
        clustering=pretrained_pipeline.klustering,
    )
    
    # Freeze optimized segmentation threshold and other parameters
    pipeline.freeze({
        "segmentation": {
            "threshold": best_segmentation_threshold,
            "min_duration_off": 0.0,
        },
        "clustering": {
            "method": "centroid",
            "min_cluster_size": 15,
        },
    })
    
    # Create optimizer
    optimizer = Optimizer(pipeline)
    
    # Optimize clustering threshold
    iterations = optimizer.tune_iter(dev_set, show_progress=False)
    
    best_loss = 1.0
    best_clustering_threshold = None
    
    for i, iteration in enumerate(iterations):
        # Track best clustering threshold
        current_threshold = iteration['params']['clustering']['threshold']
        print(f"Best clustering threshold so far: {current_threshold}")
        
        # Break after 20 iterations as in the original code
        if i >= 40:
            break
    
    # Get the best clustering threshold
    best_clustering_threshold = optimizer.best_params['clustering']['threshold']
    print(f"Final best clustering threshold: {best_clustering_threshold}")
    
    # Create final fine-tuned pipeline
    finetuned_pipeline = SpeakerDiarization(
        segmentation=model_path,
        embedding=pretrained_pipeline.embedding,
        embedding_exclude_overlap=pretrained_pipeline.embedding_exclude_overlap,
        clustering=pretrained_pipeline.klustering,
    )
    
    # Instantiate pipeline with optimized parameters
    finetuned_pipeline.instantiate({
        "segmentation": {
            "threshold": best_segmentation_threshold,
            "min_duration_off": 0.0,
        },
        "clustering": {
            "method": "centroid",
            "min_cluster_size": 15,
            "threshold": best_clustering_threshold,
        },
    })
    
    # Evaluate performance (similar to original code)
    metric = DiarizationErrorRate()
    for file in database.test():
        # Apply fine-tuned pipeline
        file["finetuned pipeline"] = finetuned_pipeline(file)
        
        # Evaluate performance
        metric(file["annotation"], file["finetuned pipeline"], uem=file["annotated"])
    
    # Print overall performance
    print(f"The finetuned pipeline reaches a Diarization Error Rate (DER) of {100 * abs(metric):.1f}%")
    
    # Save optimal parameters
    optimal_params = {
        "segmentation": {
            "threshold": best_segmentation_threshold,
            "min_duration_off": 0.0,
        },
        "clustering": {
            "method": "centroid",
            "min_cluster_size": 15,
            "threshold": best_clustering_threshold
        }
    }
    
    with open(optimization_file, 'w') as f:
        json.dump(optimal_params, f, indent=2)
    
    print(f"Optimization completed and saved to {optimization_file}")
    return optimal_params