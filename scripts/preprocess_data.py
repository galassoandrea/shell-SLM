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
    # Load raw dataset
    raw_path = os.path.join("data", "raw")
    raw_data = load_from_disk(raw_path)

    # Add the system role to each row
    dataset = raw_data.map(add_system_prompt)

    # Apply safety filter to each row
    dataset = dataset.filter(filter_linux_only)

    # Save preprocessed dataset in the appropriate folder
    preprocessed_path = os.path.join("data", "processed")
    dataset.save_to_disk(preprocessed_path)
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