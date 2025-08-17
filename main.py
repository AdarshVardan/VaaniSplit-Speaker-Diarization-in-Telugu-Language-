from run_full_pipeline import run_full_pipeline123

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
    chunk_minutes=20
    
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
    
    # Run the full pipeline with the specified parameters
    results = run_full_pipeline123(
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