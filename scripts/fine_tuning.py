from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from datasets import load_from_disk
from trl import SFTTrainer, SFTConfig
import os

# Define model path
model_path = "unsloth/Qwen3.5-4B"

# Load pretrained model using unsloth
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_path,
    load_in_4bit=True,
    max_seq_length=2048
)

# Add LoRA adapters for peft (these are the only parameters that will be updated)
model = FastLanguageModel.get_peft_model(
    model=model,
    r = 16,
    lora_alpha = 16,
    lora_dropout = 0,
    target_modules="all-linear" # Add adapters to all linear layers
)

# Load preprocessed dataset
data_path = os.path.join("data", "processed")
train_path = os.path.join(data_path, "train")
dataset = load_from_disk(train_path)

# Define function to format input into the model's chat template (ChatML)
def apply_chat_template(example, tokenizer):
    system_role = example['system']
    user = example['instruction'] + "\n" + example['input'] if example['input'] else example['instruction']
    output = example['output']

    template = (
        f"<|im_start|>system\n{system_role}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{output}<|im_end|>{tokenizer.eos_token}"
    )
    return {"text": template}

# Apply chat-template to each row of the dataset
dataset = dataset.map(apply_chat_template, fn_kwargs={"tokenizer": tokenizer})

# Keep only the template column (the other ones are not needed for training)
dataset = dataset.remove_columns(["system", "input", "instruction", "output"])

# Define trainer configuration
args = SFTConfig(
    dataset_text_field = "text",
    per_device_train_batch_size = 64,
    warmup_steps = 5,
    num_train_epochs= 2,
    learning_rate = 2e-4,
    packing=True,
    logging_steps = 5,
    optim = "adamw_8bit",
    weight_decay = 0.001,
    lr_scheduler_type = "cosine",
    seed = 3407,
    report_to = "none"
)

# Specify which token the tokenizer should use for padding
tokenizer.pad_token = tokenizer.eos_token

# Define the trainer
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=args
)

# Tell the model to ignore the loss on the user's inputs during training
trainer = train_on_responses_only(
    trainer,
    instruction_part = "<|im_start|>user\n",
    response_part = "<|im_start|>assistant\n",
)

# Train the model
trainer.train()

# Save the LoRA adapters locally
model.save_pretrained("qwen3.5_4b_linux_lora")
tokenizer.save_pretrained("qwen3.5_4b_linux_lora")

# Save also as GGUF
model.save_pretrained_gguf(
    "qwen3.5_4b_linux_gguf",
    tokenizer, 
    quantization_method = "q8_0"
)