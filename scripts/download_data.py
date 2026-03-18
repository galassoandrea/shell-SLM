import os
from datasets import load_dataset

def download_data():
    # Define raw data path
    raw_path = os.path.join("data", "raw")

    # Load the first 10000 rows from NL2SH-ALPACA dataset from HuggingFace
    print("Downloading dataset...")
    dataset = load_dataset("abandonedmonk/NL2SH-ALPACA", split="train[:10000]")

    # Save the raw dataset inside the corresponding folder
    dataset.save_to_disk(raw_path)
    print(f"Dataset saved to: {raw_path}")

if __name__ == "__main__":
    download_data()