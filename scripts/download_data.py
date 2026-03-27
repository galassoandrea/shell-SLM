import os
from datasets import load_dataset

def download_data():
    # Define data paths
    raw_path = os.path.join("data", "raw")
    train_path = os.path.join(raw_path, "train")
    test_path = os.path.join(raw_path, "test") 

    print("Downloading dataset...")

    # Load the first 10000 rows from the training data from NL2SH-ALPACA dataset from HuggingFace
    train_dataset = load_dataset("abandonedmonk/NL2SH-ALPACA", split="train[:10000]")
    
    # Load all the rows from the test data
    test_dataset = load_dataset("abandonedmonk/NL2SH-ALPACA", split="test")

    # Save the raw datasets inside the corresponding folders
    train_dataset.save_to_disk(train_path)
    test_dataset.save_to_disk(test_path)
    print(f"Dataset saved to: {raw_path}")

if __name__ == "__main__":
    download_data()