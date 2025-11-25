import shutil
import os

def download_data():
    """
    Download the SpamAssassin dataset if it doesn't already exist.
    Checks for existing data directory before downloading to save time.
    
    Note: Requires 'kagglehub' package only if data needs to be downloaded.
    If data already exists, kagglehub is not needed.
    """
    target_dir = os.path.join(os.getcwd(), 'data')
    
    if os.path.exists(target_dir):
        print(f"Dataset already exists at '{target_dir}'. Skipping download.")
        return
    
    try:
        import kagglehub
    except ImportError:
        print("\nERROR: 'kagglehub' package is not installed.")
        print("Please install it using: pip install kagglehub")
        print("\nAlternatively, manually download the dataset and place it in the 'data' folder.")
        return
    
    print("Downloading dataset using kagglehub...")
    try:
        path = kagglehub.dataset_download("beatoa/spamassassin-public-corpus")
        print(f"Downloaded to: {path}")

        print(f"Copying data to {target_dir}...")
        shutil.copytree(path, target_dir)
        print("Data downloaded and copied successfully.")
    except Exception as e:
        print(f"\nERROR: Failed to download dataset: {e}")
        print("Please manually download the SpamAssassin corpus and place it in the 'data' folder.")
