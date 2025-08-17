import os
import sys
from run_full_pipeline import run_full_pipeline123_emb

if __name__ == "__main__":
    # Define default parameters
    data_dir = r"C:\Users\rudhi\Downloads\Movies_Dataset\annotations"
    model_dir = r"C:\Users\rudhi\Downloads\Movies_Dataset\annotations\models"
    batch_size = 24
    learning_rate = 3e-4
    num_epochs = 30
    test_file = None  # Set to a specific file path if needed
    grid_search = False
    max_test_files = None
    chunk_minutes = 20
    
    # Check for UMAP availability
    try:
        import umap
        print("UMAP is available for embedding visualization")
    except ImportError:
        print("UMAP is not available, PCA will be used for embedding visualization")
        print("To install UMAP: pip install umap-learn")
    
    # Print parameters for reference
    print(f"Running with parameters:")
    print(f"  - data_dir: {data_dir}")
    print(f"  - model_dir: {model_dir}")
    print(f"  - batch_size: {batch_size}")
    print(f"  - learning_rate: {learning_rate}")
    print(f"  - num_epochs: {num_epochs}")
    print(f"  - test_file: {test_file}")
    print(f"  - grid_search: {grid_search}")
    print(f"  - max_test_files: {max_test_files}")
    print(f"  - chunk_minutes: {chunk_minutes}")
    
    # Run the full pipeline with the specified parameters
    results = run_full_pipeline123_emb(
        data_dir=data_dir,
        model_dir=model_dir,
        batch_size=batch_size,
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        test_file=test_file,
        grid_search=grid_search,
        max_test_files=max_test_files,
        chunk_minutes=chunk_minutes
    )
    
    # The results variable now contains:
    # - pipeline: The trained diarization pipeline
    # - database: The database object
    # - evaluation: Evaluation results
    # - model_dir: Path to the saved model
    # - results_dir: Path to the results
    
    print("Pipeline execution completed successfully!")
    
    # Print a summary of results if available
    if 'evaluation' in results and results['evaluation']:
        eval_results = results['evaluation']
        print("\nEvaluation Summary:")
        if 'average_der' in eval_results:
            print(f"  - Average DER: {eval_results['average_der']:.4f}")
        
        if 'error_components' in eval_results:
            error_components = eval_results['error_components']
            print("  - Error Components:")
            print(f"    - Confusion: {error_components.get('confusion', 'N/A'):.4f}")
            print(f"    - False Alarm: {error_components.get('false_alarm', 'N/A'):.4f}")
            print(f"    - Missed Detection: {error_components.get('missed_detection', 'N/A'):.4f}")
        
        if 'test_files' in eval_results:
            print(f"  - Test Files Evaluated: {eval_results['test_files']}")
            
    print(f"\nResults saved to: {results['results_dir']}")