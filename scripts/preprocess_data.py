from datasets import load_from_disk
import os
import re

# Define system role
SYSTEM_PROMPT = """You are a Linux System Automator. \
Your goal is to convert natural language instructions into precise, \
safe Bash commands. Given the following instruction, \
output a JSON object with two keys: 'command' (the string to execute) \
and 'safety_warning' (a string describing eventual risks, or 'none')."""

def preprocess_data():
    # Load raw datasets
    raw_path = os.path.join("data", "raw")
    train_path = os.path.join(raw_path, "train")
    test_path = os.path.join(raw_path, "test")
    train_data = load_from_disk(train_path)
    test_data = load_from_disk(test_path)

    # Add the system role to each row
    train_data = train_data.map(add_system_prompt)
    test_data = test_data.map(add_system_prompt)

    # Apply safety filter to each row
    train_data = train_data.filter(filter_linux_only)
    test_data = test_data.filter(filter_linux_only)

    # Save preprocessed datasets in the appropriate folders
    preprocessed_path = os.path.join("data", "processed")
    train_path = os.path.join(preprocessed_path, "train")
    test_path = os.path.join(preprocessed_path, "test")
    train_data.save_to_disk(train_path)
    test_data.save_to_disk(test_path)
    print(f"Preprocessed dataset saved to: {preprocessed_path}")

# Add the system role to each row of the dataset
def add_system_prompt(example):
    example["system"] = SYSTEM_PROMPT
    return example

# Define a safety filter to ensure the dataset doesn't include Windows keywords
def filter_linux_only(example):
    output = example["output"]
    # Regex for Windows Drive Letters (C:\) or PowerShell Cmdlets (Get-Item)
    windows_patterns = [
        r'[a-zA-Z]:\\',         # Drive letters
        r'\%[a-zA-Z0-9]+\%',    # %ENV_VARS%
        r'^[Gg]et-', r'^[Ss]et-', r'^[Nn]ew-', # PS Cmdlets
        r'\.exe', r'\.bat'      # Windows extensions
    ]
    return not any(re.search(p, output) for p in windows_patterns)

if __name__ == "__main__":
    preprocess_data()