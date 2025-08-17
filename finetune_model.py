import os
import shutil
import numpy as np
import torch
import random
from datetime import datetime
from types import MethodType
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from pyannote.audio import Model
from pyannote.audio.tasks import Segmentation
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor

from prepare_data import prepare_data

def finetune_model(
    data_dir, 
    model_output_dir, 
    num_epochs=30,  
    batch_size=16, 
    learning_rate=1e-4, 
    pretrained_model_name="pyannote/segmentation",
    auth_token=None,
    force_retrain=False
):
    """
    Fine-tune a speaker diarization model following PyAnnote's approach
    
    Args:
        data_dir: Directory containing the data
        model_output_dir: Directory to save the model
        num_epochs: Number of epochs to train
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        pretrained_model_name: Name of pretrained model
        auth_token: Authentication token for HuggingFace
        force_retrain: Force retraining even if a model exists
        
    Returns:
        str: Path to the fine-tuned model checkpoint
    """
    # Create output directory if it doesn't exist
    os.makedirs(model_output_dir, exist_ok=True)
    
    # Path for the best model checkpoint
    best_model_checkpoint = os.path.join(model_output_dir, "best_model.ckpt")
    
    # Check for existing best model checkpoint
    if os.path.exists(best_model_checkpoint) and not force_retrain:
        print(f"Found existing best model checkpoint: {best_model_checkpoint}")
        print("Loading existing model instead of retraining.")
        return best_model_checkpoint
    
    # Get auth token from environment if not provided
    if auth_token is None:
        auth_token = os.environ.get("HF_TOKEN", None)
        if auth_token is None:
            print("Warning: No HuggingFace token provided. Using default token.")
            auth_token = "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"
    
    # Check for CUDA availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Prepare data
    database = prepare_data(data_dir)
    
    if len(database._train) == 0:
        print("ERROR: No training data found. Cannot proceed with fine-tuning.")
        return None
    
    # Load pretrained model
    try:
        # Set environment variables to prevent numerical issues
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Set fixed seeds for reproducibility
        seed = 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        model = Model.from_pretrained(pretrained_model_name, use_auth_token=auth_token)
        print("Successfully loaded pretrained model")
        
        # Create task for fine-tuning
        task = Segmentation(
            database,
            duration=model.specifications.duration,
            max_num_speakers=len(model.specifications.classes),
            batch_size=batch_size,  # Using the parameter value
            num_workers=0,  # Increased from 0
            loss="bce",
            vad_loss="bce"
        )
        model.task = task
        model.prepare_data()
        model.setup()
        
        # Configure optimizer with Adam and weight decay for regularization
        def configure_optimizers(self):
            optimizer = Adam(self.parameters(), lr=learning_rate, weight_decay=1e-4)
            scheduler = ReduceLROnPlateau(
                optimizer, 
                mode='min', 
                factor=0.5, 
                patience=5, 
                verbose=True
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "loss/val",  # FIXED: Changed from val_loss to loss/val
                    "interval": "epoch",
                    "frequency": 1
                }
            }
        
        model.configure_optimizers = MethodType(configure_optimizers, model)
        
        # Set up callbacks for training
        # Get monitor metrics
        monitor, direction = task.val_monitor
        
        # Create checkpoint callback with best model naming
        checkpoint = ModelCheckpoint(
            dirpath=model_output_dir,
            filename="best_model",  # This will save as best_model.ckpt
            monitor=monitor,
            mode=direction,
            save_top_k=1,
            every_n_epochs=1,
            save_last=True,  # Also save last model
            save_weights_only=False,
            verbose=True,
        )
        
        # Create early stopping callback with increased patience
        early_stopping = EarlyStopping(
            monitor=monitor,
            mode=direction,
            min_delta=0.001,  # More strict improvement criterion
            patience=10,  # Increased from 5
            strict=False,
            verbose=True,
        )
        
        # Learning rate monitor
        lr_monitor = LearningRateMonitor(logging_interval='epoch')
        
        # Set up callbacks list
        try:
            from pytorch_lightning.callbacks import RichProgressBar
            callbacks = [RichProgressBar(), checkpoint, early_stopping, lr_monitor]
        except ImportError:
            callbacks = [checkpoint, early_stopping, lr_monitor]
        
        # Configure the trainer with more epochs and gradient accumulation
        trainer = Trainer(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            callbacks=callbacks,
            max_epochs=num_epochs,
            gradient_clip_val=1.0,  # Increased from 0.1
            precision=32,
            deterministic=True,
            enable_progress_bar=True,
            enable_model_summary=True,
            check_val_every_n_epoch=1,
            num_sanity_val_steps=2,  # Increased from 0
            accumulate_grad_batches=2  # Gradient accumulation to simulate larger batch
        )
        
        print(f"Starting fine-tuning with {num_epochs} epochs")
        trainer.fit(model)
        
        # Robust checkpoint retrieval
        best_model_path = None
        if hasattr(checkpoint, 'best_model_path'):
            best_model_path = checkpoint.best_model_path
        
        if best_model_path and os.path.exists(best_model_path):
            # Ensure the best model is saved with a consistent name
            if best_model_path != best_model_checkpoint:
                shutil.copy(best_model_path, best_model_checkpoint)
                print(f"Best model saved as {best_model_checkpoint}")
            return best_model_checkpoint
        
        # Fallback checkpoint creation
        if os.path.exists(best_model_checkpoint):
            print(f"Using existing best model checkpoint: {best_model_checkpoint}")
            return best_model_checkpoint
        
        # Absolute fallback
        print("Training failed to produce a valid checkpoint.")
        return pretrained_model_name
        
    except Exception as e:
        import traceback
        print(f"Error during training: {e}")
        traceback.print_exc()
        
        # If we reach here, try to return a valid model path
        fallback_model = pretrained_model_name
        print(f"Training failed. Using original model: {fallback_model}")
        return fallback_model


import os
import shutil
import numpy as np
import torch
import random
from datetime import datetime
from types import MethodType
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from pyannote.audio import Model
from pyannote.audio.tasks import Segmentation
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor

from prepare_data import prepare_data

def finetune_model_new1(
    data_dir, 
    model_output_dir, 
    num_epochs=35,  # Slightly increased for better convergence
    batch_size=16,  # Keep batch size as in your working version
    learning_rate=8e-5,  # Slightly reduced for better generalization
    pretrained_model_name="pyannote/segmentation",
    auth_token=None,
    force_retrain=False
):
    """
    Fine-tune a speaker diarization model following PyAnnote's approach
    
    Args:
        data_dir: Directory containing the data
        model_output_dir: Directory to save the model
        num_epochs: Number of epochs to train
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        pretrained_model_name: Name of pretrained model
        auth_token: Authentication token for HuggingFace
        force_retrain: Force retraining even if a model exists
        
    Returns:
        str: Path to the fine-tuned model checkpoint
    """
    # Create output directory if it doesn't exist
    os.makedirs(model_output_dir, exist_ok=True)
    
    # Path for the best model checkpoint
    best_model_checkpoint = os.path.join(model_output_dir, "best_model.ckpt")
    
    # Check for existing best model checkpoint
    if os.path.exists(best_model_checkpoint) and not force_retrain:
        print(f"Found existing best model checkpoint: {best_model_checkpoint}")
        print("Loading existing model instead of retraining.")
        return best_model_checkpoint
    
    # Get auth token from environment if not provided
    if auth_token is None:
        auth_token = os.environ.get("HF_TOKEN", None)
        if auth_token is None:
            print("Warning: No HuggingFace token provided. Using default token.")
            auth_token = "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"
    
    # Check for CUDA availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Prepare data
    database = prepare_data(data_dir)
    
    if len(database._train) == 0:
        print("ERROR: No training data found. Cannot proceed with fine-tuning.")
        return None
    
    # Load pretrained model
    try:
        # Set environment variables to prevent numerical issues
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Set fixed seeds for reproducibility
        seed = 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        model = Model.from_pretrained(pretrained_model_name, use_auth_token=auth_token)
        print("Successfully loaded pretrained model")
        
        # Create task for fine-tuning
        task = Segmentation(
            database,
            duration=model.specifications.duration,
            max_num_speakers=len(model.specifications.classes),
            batch_size=batch_size,
            num_workers=0,  # Slightly increased for better data loading
            loss="bce",
            vad_loss="bce"
        )
        model.task = task
        model.prepare_data()
        model.setup()
        
        # Configure optimizer with Adam and weight decay for regularization
        def configure_optimizers(self):
            optimizer = Adam(self.parameters(), lr=learning_rate, weight_decay=1.5e-4)  # Slightly increased weight decay
            scheduler = ReduceLROnPlateau(
                optimizer, 
                mode='min', 
                factor=0.6,  # Slightly more aggressive reduction
                patience=5, 
                verbose=True
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "loss/val",
                    "interval": "epoch",
                    "frequency": 1
                }
            }
        
        model.configure_optimizers = MethodType(configure_optimizers, model)
        
        # Set up callbacks for training
        # Get monitor metrics
        monitor, direction = task.val_monitor
        
        # Create checkpoint callback with best model naming
        checkpoint = ModelCheckpoint(
            dirpath=model_output_dir,
            filename="best_model",
            monitor=monitor,
            mode=direction,
            save_top_k=1,
            every_n_epochs=1,
            save_last=True,
            save_weights_only=False,
            verbose=True,
        )
        
        # Create early stopping callback with increased patience
        early_stopping = EarlyStopping(
            monitor=monitor,
            mode=direction,
            min_delta=0.001,
            patience=12,  # Slightly increased patience
            strict=False,
            verbose=True,
        )
        
        # Learning rate monitor
        lr_monitor = LearningRateMonitor(logging_interval='epoch')
        
        # Set up callbacks list
        try:
            from pytorch_lightning.callbacks import RichProgressBar
            callbacks = [RichProgressBar(), checkpoint, early_stopping, lr_monitor]
        except ImportError:
            callbacks = [checkpoint, early_stopping, lr_monitor]
        
        # Configure the trainer
        trainer = Trainer(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            callbacks=callbacks,
            max_epochs=num_epochs,
            gradient_clip_val=1.0,
            precision=32,
            deterministic=True,
            enable_progress_bar=True,
            enable_model_summary=True,
            check_val_every_n_epoch=1,
            num_sanity_val_steps=2,
            accumulate_grad_batches=3  # Slightly increased for larger effective batch
        )
        
        print(f"Starting fine-tuning with {num_epochs} epochs")
        trainer.fit(model)
        
        # Robust checkpoint retrieval
        best_model_path = None
        if hasattr(checkpoint, 'best_model_path'):
            best_model_path = checkpoint.best_model_path
        
        if best_model_path and os.path.exists(best_model_path):
            # Ensure the best model is saved with a consistent name
            if best_model_path != best_model_checkpoint:
                shutil.copy(best_model_path, best_model_checkpoint)
                print(f"Best model saved as {best_model_checkpoint}")
            return best_model_checkpoint
        
        # Fallback to last checkpoint when best isn't found
        last_model_path = os.path.join(model_output_dir, "last.ckpt")
        if os.path.exists(last_model_path):
            shutil.copy(last_model_path, best_model_checkpoint)
            print(f"Using last model as best: {best_model_checkpoint}")
            return best_model_checkpoint
        
        # Absolute fallback
        print("Training failed to produce a valid checkpoint.")
        return pretrained_model_name
        
    except Exception as e:
        import traceback
        print(f"Error during training: {e}")
        traceback.print_exc()
        
        # If we reach here, try to return a valid model path
        fallback_model = pretrained_model_name
        print(f"Training failed. Using original model: {fallback_model}")
        return fallback_model

import os
import shutil
import numpy as np
import torch
import random
from datetime import datetime
from types import MethodType
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from pyannote.audio import Model
from pyannote.audio.tasks import Segmentation
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor

from prepare_data import prepare_data

def finetune_model_new2(
    data_dir, 
    model_output_dir, 
    num_epochs=40,   
    batch_size=16, 
    learning_rate=5e-5,  
    pretrained_model_name="pyannote/segmentation",
    auth_token=None,
    force_retrain=False
):
    """
    Fine-tune a speaker diarization model following PyAnnote's approach
    with improvements to reduce overfitting
    
    Args:
        data_dir: Directory containing the data
        model_output_dir: Directory to save the model
        num_epochs: Number of epochs to train
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        pretrained_model_name: Name of pretrained model
        auth_token: Authentication token for HuggingFace
        force_retrain: Force retraining even if a model exists
        
    Returns:
        str: Path to the fine-tuned model checkpoint
    """
    # Create output directory if it doesn't exist
    os.makedirs(model_output_dir, exist_ok=True)
    
    # Path for the best model checkpoint
    best_model_checkpoint = os.path.join(model_output_dir, "best_model.ckpt")
    
    # Check for existing best model checkpoint
    if os.path.exists(best_model_checkpoint) and not force_retrain:
        print(f"Found existing best model checkpoint: {best_model_checkpoint}")
        print("Loading existing model instead of retraining.")
        return best_model_checkpoint
    
    # Get auth token from environment if not provided
    if auth_token is None:
        auth_token = os.environ.get("HF_TOKEN", None)
        if auth_token is None:
            print("Warning: No HuggingFace token provided. Using default token.")
            auth_token = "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"
    
    # Check for CUDA availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Prepare data
    database = prepare_data(data_dir)
    
    if len(database._train) == 0:
        print("ERROR: No training data found. Cannot proceed with fine-tuning.")
        return None
    
    # Create validation/train split for stronger validation
    validation_ratio = 0.2
    train_files = list(database._train)
    random.shuffle(train_files)
    
    validation_size = int(len(train_files) * validation_ratio)
    validation_files = train_files[:validation_size]
    new_train_files = train_files[validation_size:]
    
    print(f"Split training set: {len(new_train_files)} for training, {len(validation_files)} for validation")
    
    # Update database train files
    database._train = new_train_files
    
    # Load pretrained model
    try:
        # Set environment variables to prevent numerical issues
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Set fixed seeds for reproducibility
        seed = 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        model = Model.from_pretrained(pretrained_model_name, use_auth_token=auth_token)
        print("Successfully loaded pretrained model")
        
        # Create task for fine-tuning with stronger regularization
        task = Segmentation(
            database,
            duration=model.specifications.duration,
            max_num_speakers=len(model.specifications.classes),
            batch_size=batch_size,
            num_workers=0,
            loss="bce",
            vad_loss="bce"
        )
        model.task = task
        model.prepare_data()
        model.setup()
        
        # Custom forward function with dropout and augmentation for regularization
        original_forward = model.forward
        
        def forward_with_regularization(self, waveform, *args, **kwargs):
            if self.training:
                # Dropout with 15% probability (slightly reduced from previous)
                mask = torch.rand_like(waveform) > 0.15
                waveform = waveform * mask.float()
                
                # Random amplitude scaling (0.9 to 1.1)
                scale = torch.FloatTensor(1).uniform_(0.9, 1.1).to(waveform.device)
                waveform = waveform * scale
                
                # Add small Gaussian noise
                noise = torch.randn_like(waveform) * 0.01
                waveform = waveform + noise
            
            return original_forward(waveform, *args, **kwargs)
        
        model.forward = MethodType(forward_with_regularization, model)
        
        # Configure optimizer with adaptive learning rate and regularization
        def configure_optimizers(self):
            optimizer = Adam(
                self.parameters(), 
                lr=learning_rate, 
                weight_decay=1.5e-4,  # Moderate weight decay
                betas=(0.9, 0.999)
            )
            
            # Cosine annealing with warm restart-like behavior
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=num_epochs,
                eta_min=learning_rate / 10  # More aggressive learning rate decay
            )
            
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1
                }
            }
        
        model.configure_optimizers = MethodType(configure_optimizers, model)
        
        # Set up callbacks for training
        # Get monitor metrics
        monitor, direction = task.val_monitor
        
        # Create checkpoint callback with best model naming
        checkpoint = ModelCheckpoint(
            dirpath=model_output_dir,
            filename="best_model",
            monitor=monitor,
            mode=direction,
            save_top_k=1,
            every_n_epochs=1,
            save_last=True,
            save_weights_only=False,
            verbose=True,
        )
        
        # Create early stopping callback with patience to prevent overfitting
        early_stopping = EarlyStopping(
            monitor=monitor,
            mode=direction,
            min_delta=0.0005,  # More strict improvement criterion
            patience=10,  # Moderate patience
            strict=False,
            verbose=True,
        )
        
        # Learning rate monitor
        lr_monitor = LearningRateMonitor(logging_interval='epoch')
        
        # Set up callbacks list
        try:
            from pytorch_lightning.callbacks import RichProgressBar
            callbacks = [RichProgressBar(), checkpoint, early_stopping, lr_monitor]
        except ImportError:
            callbacks = [checkpoint, early_stopping, lr_monitor]
        
        # Configure the trainer with more robust settings
        trainer = Trainer(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            callbacks=callbacks,
            max_epochs=num_epochs,
            gradient_clip_val=0.5,  # Reduced gradient clipping
            precision=32,
            deterministic=True,
            enable_progress_bar=True,
            enable_model_summary=True,
            check_val_every_n_epoch=1,
            num_sanity_val_steps=2,
            accumulate_grad_batches=2,  # Reduced gradient accumulation
            log_every_n_steps=10
        )
        
        print(f"Starting fine-tuning with {num_epochs} epochs")
        trainer.fit(model)
        
        # Robust checkpoint retrieval
        best_model_path = None
        if hasattr(checkpoint, 'best_model_path'):
            best_model_path = checkpoint.best_model_path
        
        if best_model_path and os.path.exists(best_model_path):
            # Ensure the best model is saved with a consistent name
            if best_model_path != best_model_checkpoint:
                shutil.copy(best_model_path, best_model_checkpoint)
                print(f"Best model saved as {best_model_checkpoint}")
            return best_model_checkpoint
        
        # Fallback to last checkpoint when best isn't found
        last_model_path = os.path.join(model_output_dir, "last.ckpt")
        if os.path.exists(last_model_path):
            shutil.copy(last_model_path, best_model_checkpoint)
            print(f"Using last model as best: {best_model_checkpoint}")
            return best_model_checkpoint
        
        # Absolute fallback
        print("Training failed to produce a valid checkpoint.")
        return pretrained_model_name
        
    except Exception as e:
        import traceback
        print(f"Error during training: {e}")
        traceback.print_exc()
        
        # If we reach here, try to return a valid model path
        fallback_model = pretrained_model_name
        print(f"Training failed. Using original model: {fallback_model}")
        return fallback_model
    
    import os
import shutil
import numpy as np
import torch
import random
from datetime import datetime
from types import MethodType
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from pyannote.audio import Model
from pyannote.audio.tasks import Segmentation
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor

from prepare_data import prepare_data

def finetune_model_new3(
    data_dir, 
    model_output_dir, 
    num_epochs=45,  
    batch_size=20,  
    learning_rate=7e-5,  
    pretrained_model_name="pyannote/segmentation",
    auth_token=None,
    force_retrain=False
):
    """
    Fine-tune a speaker diarization model following PyAnnote's approach
    with improvements to reduce overfitting
    
    Args:
        data_dir: Directory containing the data
        model_output_dir: Directory to save the model
        num_epochs: Number of epochs to train
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        pretrained_model_name: Name of pretrained model
        auth_token: Authentication token for HuggingFace
        force_retrain: Force retraining even if a model exists
        
    Returns:
        str: Path to the fine-tuned model checkpoint
    """
    # Create output directory if it doesn't exist
    os.makedirs(model_output_dir, exist_ok=True)
    
    # Path for the best model checkpoint
    best_model_checkpoint = os.path.join(model_output_dir, "best_model.ckpt")
    
    # Check for existing best model checkpoint
    if os.path.exists(best_model_checkpoint) and not force_retrain:
        print(f"Found existing best model checkpoint: {best_model_checkpoint}")
        print("Loading existing model instead of retraining.")
        return best_model_checkpoint
    
    # Get auth token from environment if not provided
    if auth_token is None:
        auth_token = os.environ.get("HF_TOKEN", None)
        if auth_token is None:
            print("Warning: No HuggingFace token provided. Using default token.")
            auth_token = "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"
    
    # Check for CUDA availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Prepare data
    database = prepare_data(data_dir)
    
    if len(database._train) == 0:
        print("ERROR: No training data found. Cannot proceed with fine-tuning.")
        return None
    
    # Create validation/train split for stronger validation
    validation_ratio = 0.15  # Slightly reduced to provide more training data
    train_files = list(database._train)
    random.shuffle(train_files)
    
    validation_size = int(len(train_files) * validation_ratio)
    validation_files = train_files[:validation_size]
    new_train_files = train_files[validation_size:]
    
    print(f"Split training set: {len(new_train_files)} for training, {len(validation_files)} for validation")
    
    # Update database train files
    database._train = new_train_files
    
    # Load pretrained model
    try:
        # Set environment variables to prevent numerical issues
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Set fixed seeds for reproducibility
        seed = 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        model = Model.from_pretrained(pretrained_model_name, use_auth_token=auth_token)
        print("Successfully loaded pretrained model")
        
        # Create task for fine-tuning with stronger regularization
        task = Segmentation(
            database,
            duration=model.specifications.duration,
            max_num_speakers=len(model.specifications.classes),
            batch_size=batch_size,
            num_workers=0,  # Increased for better data loading
            loss="bce",
            vad_loss="bce"
        )
        model.task = task
        model.prepare_data()
        model.setup()
        
        # Custom forward function with mild regularization
        original_forward = model.forward
        
        def forward_with_regularization(self, waveform, *args, **kwargs):
            if self.training:
                # Mild dropout (8%)
                mask = torch.rand_like(waveform) > 0.08
                waveform = waveform * mask.float()
                
                # Very small amplitude scaling to preserve signal integrity
                scale = torch.FloatTensor(1).uniform_(0.95, 1.05).to(waveform.device)
                waveform = waveform * scale
                
                # Add very small Gaussian noise
                noise = torch.randn_like(waveform) * 0.005
                waveform = waveform + noise
            
            return original_forward(waveform, *args, **kwargs)
        
        model.forward = MethodType(forward_with_regularization, model)
        
        # Configure optimizer with carefully tuned hyperparameters
        def configure_optimizers(self):
            optimizer = Adam(
                self.parameters(), 
                lr=learning_rate, 
                weight_decay=1.2e-4,  # Carefully tuned weight decay
                betas=(0.9, 0.999)
            )
            
            # Cosine annealing with moderate decay
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=num_epochs,
                eta_min=learning_rate / 15  # Moderate learning rate decay
            )
            
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1
                }
            }
        
        model.configure_optimizers = MethodType(configure_optimizers, model)
        
        # Set up callbacks for training
        # Get monitor metrics
        monitor, direction = task.val_monitor
        
        # Create checkpoint callback with best model naming
        checkpoint = ModelCheckpoint(
            dirpath=model_output_dir,
            filename="best_model",
            monitor=monitor,
            mode=direction,
            save_top_k=1,
            every_n_epochs=1,
            save_last=True,
            save_weights_only=False,
            verbose=True,
        )
        
        # Create early stopping callback with balanced patience
        early_stopping = EarlyStopping(
            monitor=monitor,
            mode=direction,
            min_delta=0.001,  # Balanced improvement criterion
            patience=8,  # Carefully selected patience value
            strict=False,
            verbose=True,
        )
        
        # Learning rate monitor
        lr_monitor = LearningRateMonitor(logging_interval='epoch')
        
        # Set up callbacks list
        try:
            from pytorch_lightning.callbacks import RichProgressBar
            callbacks = [RichProgressBar(), checkpoint, early_stopping, lr_monitor]
        except ImportError:
            callbacks = [checkpoint, early_stopping, lr_monitor]
        
        # Configure the trainer with balanced settings
        trainer = Trainer(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            callbacks=callbacks,
            max_epochs=num_epochs,
            gradient_clip_val=0.75,  # Balanced gradient clipping
            precision=32,
            deterministic=True,
            enable_progress_bar=True,
            enable_model_summary=True,
            check_val_every_n_epoch=1,
            num_sanity_val_steps=2,
            accumulate_grad_batches=3,  # Balanced gradient accumulation
            log_every_n_steps=10
        )
        
        print(f"Starting fine-tuning with {num_epochs} epochs")
        trainer.fit(model)
        
        # Robust checkpoint retrieval
        best_model_path = None
        if hasattr(checkpoint, 'best_model_path'):
            best_model_path = checkpoint.best_model_path
        
        if best_model_path and os.path.exists(best_model_path):
            # Ensure the best model is saved with a consistent name
            if best_model_path != best_model_checkpoint:
                shutil.copy(best_model_path, best_model_checkpoint)
                print(f"Best model saved as {best_model_checkpoint}")
            return best_model_checkpoint
        
        # Fallback to last checkpoint when best isn't found
        last_model_path = os.path.join(model_output_dir, "last.ckpt")
        if os.path.exists(last_model_path):
            shutil.copy(last_model_path, best_model_checkpoint)
            print(f"Using last model as best: {best_model_checkpoint}")
            return best_model_checkpoint
        
        # Absolute fallback
        print("Training failed to produce a valid checkpoint.")
        return pretrained_model_name
        
    except Exception as e:
        import traceback
        print(f"Error during training: {e}")
        traceback.print_exc()
        
        # If we reach here, try to return a valid model path
        fallback_model = pretrained_model_name
        print(f"Training failed. Using original model: {fallback_model}")
        return fallback_model
    
import os
import shutil
import numpy as np
import torch
import random
from datetime import datetime
from types import MethodType
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from pyannote.audio import Model
from pyannote.audio.tasks import Segmentation
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor

from prepare_data import prepare_data

def finetune_model_new4(
    data_dir, 
    model_output_dir, 
    num_epochs=30,  
    batch_size=24,  
    learning_rate=3e-4,  
    pretrained_model_name="pyannote/segmentation",
    auth_token=None,
    force_retrain=False
):
    """
    Fine-tune a speaker diarization model following PyAnnote's approach
    with targeted improvements to reduce DER
    
    Args:
        data_dir: Directory containing the data
        model_output_dir: Directory to save the model
        num_epochs: Number of epochs to train
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        pretrained_model_name: Name of pretrained model
        auth_token: Authentication token for HuggingFace
        force_retrain: Force retraining even if a model exists
        
    Returns:
        str: Path to the fine-tuned model checkpoint
    """
    # Create output directory if it doesn't exist
    os.makedirs(model_output_dir, exist_ok=True)
    
    # Path for the best model checkpoint
    best_model_checkpoint = os.path.join(model_output_dir, "best_model.ckpt")
    
    # Check for existing best model checkpoint
    if os.path.exists(best_model_checkpoint) and not force_retrain:
        print(f"Found existing best model checkpoint: {best_model_checkpoint}")
        print("Loading existing model instead of retraining.")
        return best_model_checkpoint
    
    # Get auth token from environment if not provided
    if auth_token is None:
        auth_token = os.environ.get("HF_TOKEN", None)
        if auth_token is None:
            print("Warning: No HuggingFace token provided. Using default token.")
            auth_token = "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"
    
    # Check for CUDA availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Prepare data
    database = prepare_data(data_dir)
    
    if len(database._train) == 0:
        print("ERROR: No training data found. Cannot proceed with fine-tuning.")
        return None
    
    # Load pretrained model
    try:
        # Set environment variables to prevent numerical issues
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Set fixed seeds for reproducibility
        seed = 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        model = Model.from_pretrained(pretrained_model_name, use_auth_token=auth_token)
        print("Successfully loaded pretrained model")
        
        # Create task for fine-tuning with optimized settings
        task = Segmentation(
            database,
            duration=model.specifications.duration,
            max_num_speakers=len(model.specifications.classes),
            batch_size=batch_size,
            num_workers=0,  # Increased for better data loading
            loss="bce",
            vad_loss="bce"
        )
        model.task = task
        model.prepare_data()
        model.setup()
        
        # Get total number of training steps for OneCycleLR
        total_steps = len(model.task.train_dataloader()) * num_epochs // 2  # Divide by 2 for gradient accumulation
        
        # Configure optimizer with AdamW and OneCycleLR scheduler
        def configure_optimizers(self):
            # Use AdamW instead of Adam for better weight decay handling
            optimizer = AdamW(
                self.parameters(), 
                lr=learning_rate, 
                weight_decay=0.05,  # Much stronger weight decay for AdamW
                betas=(0.9, 0.999)
            )
            
            # Use OneCycleLR for better convergence
            scheduler = OneCycleLR(
                optimizer,
                max_lr=learning_rate,
                total_steps=total_steps,
                pct_start=0.2,  # Warm up for 20% of training
                div_factor=25,  # Initial lr is max_lr/25
                final_div_factor=1000,  # Final lr is max_lr/25000
                anneal_strategy='cos'
            )
            
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "step",  # Change to step-based updates
                    "frequency": 1
                }
            }
        
        model.configure_optimizers = MethodType(configure_optimizers, model)
        
        # Set up callbacks for training
        # Get monitor metrics
        monitor, direction = task.val_monitor
        
        # Create checkpoint callback with best model naming
        checkpoint = ModelCheckpoint(
            dirpath=model_output_dir,
            filename="best_model",
            monitor=monitor,
            mode=direction,
            save_top_k=1,
            every_n_epochs=1,
            save_last=True,
            save_weights_only=False,
            verbose=True,
        )
        
        # Create early stopping callback with balanced patience
        early_stopping = EarlyStopping(
            monitor=monitor,
            mode=direction,
            min_delta=0.001,
            patience=6,  # Reduced patience to avoid overfitting
            strict=False,
            verbose=True,
        )
        
        # Learning rate monitor
        lr_monitor = LearningRateMonitor(logging_interval='step')
        
        # Set up callbacks list
        try:
            from pytorch_lightning.callbacks import RichProgressBar
            callbacks = [RichProgressBar(), checkpoint, early_stopping, lr_monitor]
        except ImportError:
            callbacks = [checkpoint, early_stopping, lr_monitor]
        
        # Configure the trainer with optimized settings
        trainer = Trainer(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            callbacks=callbacks,
            max_epochs=num_epochs,
            gradient_clip_val=0.5,
            precision=32,
            deterministic=True,
            enable_progress_bar=True,
            enable_model_summary=True,
            check_val_every_n_epoch=1,
            num_sanity_val_steps=2,
            accumulate_grad_batches=2,
            log_every_n_steps=10
        )
        
        print(f"Starting fine-tuning with {num_epochs} epochs")
        trainer.fit(model)
        
        # Robust checkpoint retrieval
        best_model_path = None
        if hasattr(checkpoint, 'best_model_path'):
            best_model_path = checkpoint.best_model_path
        
        if best_model_path and os.path.exists(best_model_path):
            # Ensure the best model is saved with a consistent name
            if best_model_path != best_model_checkpoint:
                shutil.copy(best_model_path, best_model_checkpoint)
                print(f"Best model saved as {best_model_checkpoint}")
            return best_model_checkpoint
        
        # Fallback to last checkpoint when best isn't found
        last_model_path = os.path.join(model_output_dir, "last.ckpt")
        if os.path.exists(last_model_path):
            shutil.copy(last_model_path, best_model_checkpoint)
            print(f"Using last model as best: {best_model_checkpoint}")
            return best_model_checkpoint
        
        # Absolute fallback
        print("Training failed to produce a valid checkpoint.")
        return pretrained_model_name
        
    except Exception as e:
        import traceback
        print(f"Error during training: {e}")
        traceback.print_exc()
        
        # If we reach here, try to return a valid model path
        fallback_model = pretrained_model_name
        print(f"Training failed. Using original model: {fallback_model}")
        return fallback_model
    
import os
import shutil
import numpy as np
import torch
import random
from datetime import datetime
from types import MethodType
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from pyannote.audio import Model
from pyannote.audio.tasks import Segmentation
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor

from prepare_data import prepare_data

def finetune_model_emb(
    data_dir, 
    model_output_dir, 
    num_epochs=30,  
    batch_size=24,  
    learning_rate=3e-4,  
    pretrained_model_name="pyannote/segmentation",
    auth_token=None,
    force_retrain=False,
    embedding_model="ecapa-tdnn"  # Added parameter for embedding model type
):
    """
    Fine-tune a speaker diarization model following PyAnnote's approach
    with targeted improvements to reduce DER
    
    Args:
        data_dir: Directory containing the data
        model_output_dir: Directory to save the model
        num_epochs: Number of epochs to train
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        pretrained_model_name: Name of pretrained model
        auth_token: Authentication token for HuggingFace
        force_retrain: Force retraining even if a model exists
        embedding_model: Type of embedding model to use ("ecapa-tdnn", "x-vector-mfcc", "x-vector-sincnet")
        
    Returns:
        str: Path to the fine-tuned model checkpoint
    """
    # Create output directory if it doesn't exist
    os.makedirs(model_output_dir, exist_ok=True)
    
   
    # Path for the best model checkpoint
    best_model_checkpoint = os.path.join(model_output_dir, "best_model.ckpt")
    
    # Check for existing best model checkpoint
    if os.path.exists(best_model_checkpoint) and not force_retrain:
        print(f"Found existing best model checkpoint for {embedding_model}: {best_model_checkpoint}")
        print("Loading existing model instead of retraining.")
        return best_model_checkpoint
    
    # Get auth token from environment if not provided
    if auth_token is None:
        auth_token = os.environ.get("HF_TOKEN", None)
        if auth_token is None:
            print("Warning: No HuggingFace token provided. Using default token.")
            auth_token = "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"
    
    # Check for CUDA availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Prepare data
    database = prepare_data(data_dir)
    
    if len(database._train) == 0:
        print("ERROR: No training data found. Cannot proceed with fine-tuning.")
        return None
    
    # Load pretrained model
    try:
        # Set environment variables to prevent numerical issues
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # Set fixed seeds for reproducibility
        seed = 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # Load the segmentation model - this is always the same regardless of embedding model
        # because we're fine-tuning the segmentation component, not the embedding component
        model = Model.from_pretrained("pyannote/segmentation", use_auth_token=auth_token)
        print(f"Successfully loaded pretrained segmentation model for {embedding_model} pipeline")
        
        # Create task for fine-tuning with optimized settings
        task = Segmentation(
            database,
            duration=model.specifications.duration,
            max_num_speakers=len(model.specifications.classes),
            batch_size=batch_size,
            num_workers=0,  # Increased for better data loading
            loss="bce",
            vad_loss="bce"
        )
        model.task = task
        model.prepare_data()
        model.setup()
        
        # Get total number of training steps for OneCycleLR
        total_steps = len(model.task.train_dataloader()) * num_epochs // 2  # Divide by 2 for gradient accumulation
        
        # Configure optimizer with AdamW and OneCycleLR scheduler
        def configure_optimizers(self):
            # Use AdamW instead of Adam for better weight decay handling
            optimizer = AdamW(
                self.parameters(), 
                lr=learning_rate, 
                weight_decay=0.05,  # Much stronger weight decay for AdamW
                betas=(0.9, 0.999)
            )
            
            # Use OneCycleLR for better convergence
            scheduler = OneCycleLR(
                optimizer,
                max_lr=learning_rate,
                total_steps=total_steps,
                pct_start=0.2,  # Warm up for 20% of training
                div_factor=25,  # Initial lr is max_lr/25
                final_div_factor=1000,  # Final lr is max_lr/25000
                anneal_strategy='cos'
            )
            
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "step",  # Change to step-based updates
                    "frequency": 1
                }
            }
        
        model.configure_optimizers = MethodType(configure_optimizers, model)
        
        # Set up callbacks for training
        # Get monitor metrics
        monitor, direction = task.val_monitor
        
        # Create checkpoint callback with best model naming
        checkpoint = ModelCheckpoint(
            dirpath=model_output_dir,
            filename="best_model",
            monitor=monitor,
            mode=direction,
            save_top_k=1,
            every_n_epochs=1,
            save_last=True,
            save_weights_only=False,
            verbose=True,
        )
        
        # Create early stopping callback with balanced patience
        early_stopping = EarlyStopping(
            monitor=monitor,
            mode=direction,
            min_delta=0.001,
            patience=5,  # Reduced patience to avoid overfitting
            strict=False,
            verbose=True,
        )
        
        # Learning rate monitor
        lr_monitor = LearningRateMonitor(logging_interval='step')
        
        # Set up callbacks list
        try:
            from pytorch_lightning.callbacks import RichProgressBar
            callbacks = [RichProgressBar(), checkpoint, early_stopping, lr_monitor]
        except ImportError:
            callbacks = [checkpoint, early_stopping, lr_monitor]
        
        # Configure the trainer with optimized settings to reduce overfitting
        trainer = Trainer(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            callbacks=callbacks,
            max_epochs=num_epochs,
            gradient_clip_val=0.5,
            precision=32,
            deterministic=True,
            enable_progress_bar=True,
            enable_model_summary=True,
            check_val_every_n_epoch=1,
            num_sanity_val_steps=2,
            accumulate_grad_batches=2,
            log_every_n_steps=10
        )
        
        print(f"Starting fine-tuning with {num_epochs} epochs using {embedding_model} embedding model")
        trainer.fit(model)
        
        # Robust checkpoint retrieval
        best_model_path = None
        if hasattr(checkpoint, 'best_model_path'):
            best_model_path = checkpoint.best_model_path
        
        if best_model_path and os.path.exists(best_model_path):
            # Ensure the best model is saved with a consistent name
            if best_model_path != best_model_checkpoint:
                shutil.copy(best_model_path, best_model_checkpoint)
                print(f"Best model saved as {best_model_checkpoint}")
            
            # Save embedding model type for later reference
            with open(os.path.join(model_output_dir, "embedding_info.json"), "w") as f:
                import json
                json.dump({"embedding_model": embedding_model}, f)
                
            return best_model_checkpoint
        
        # Fallback to last checkpoint when best isn't found
        last_model_path = os.path.join(model_output_dir, "last.ckpt")
        if os.path.exists(last_model_path):
            shutil.copy(last_model_path, best_model_checkpoint)
            print(f"Using last model as best: {best_model_checkpoint}")
            
            # Save embedding model type for later reference
            with open(os.path.join(model_output_dir, "embedding_info.json"), "w") as f:
                import json
                json.dump({"embedding_model": embedding_model}, f)
                
            return best_model_checkpoint
        
        # Absolute fallback
        print("Training failed to produce a valid checkpoint.")
        return pretrained_model_name
        
    except Exception as e:
        import traceback
        print(f"Error during training: {e}")
        traceback.print_exc()
        
        # If we reach here, try to return a valid model path
        fallback_model = pretrained_model_name
        print(f"Training failed. Using original model: {fallback_model}")
        return fallback_model