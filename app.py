import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_from_disk
import os
import torch

# Load the fine-tuned model and its tokenizer from HuggingFace
model_name = "andreagalasso99/Qwen3.5-4B-NL2SH"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Set pad token
tokenizer.pad_token = tokenizer.eos_token

# Load test data to get some suggestions
data_path = os.path.join("data", "processed")
test_path = os.path.join(data_path, "test")
test_data = load_from_disk(test_path)

# Extract suggestions from test set
num_suggestions = 5
suggestions = []
for i in range(min(num_suggestions, len(test_data))):
    item = test_data[i]
    instruction = item['instruction']
    if item['input']:
        suggestion = f"{instruction}: {item['input']}"
    else:
        suggestion = instruction
    suggestions.append(suggestion)

# Define system role
SYSTEM_PROMPT = """You are a Linux System Automator. \
Your goal is to convert natural language instructions into precise, \
safe Bash commands. Given the following instruction, \
output a JSON object with two keys: 'command' (the string to execute) \
and 'safety_warning' (a string describing eventual risks, or 'none')."""

# Generate shell command from user request
def chat(message):

    # Format input into the model's chat template (ChatML)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": message},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    with torch.no_grad():
        inputs = tokenizer(text=[prompt], return_tensors="pt").to(device)
        output_tokens = model.generate(
            **inputs,
            max_new_tokens=128,
            use_cache=True,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
        
        decoded_output = tokenizer.batch_decode(output_tokens, skip_special_tokens=False)[0]
        prediction = decoded_output[len(prompt):].split("<|im_end|>")[0].strip()
    
    return prediction

# Handle user message and generate response
def respond(message, chat_history):
    bot_message = chat(message)
    chat_history.append({"role": "user", "content": message})
    chat_history.append({"role": "assistant", "content": bot_message})
    return "", chat_history


# Create Gradio interface
with gr.Blocks(title="Shell Command Generator") as demo:
    gr.Markdown("# 🐚 Shell-SLM")
    gr.Markdown("Chat with a fine-tuned Qwen3.5-4B to generate shell commands")
    
    chatbot = gr.Chatbot(label="Chat", height=400)
    
    msg = gr.Textbox(
        label="Your request",
        placeholder="Enter your request...",
        lines=2
    )
    submit_btn = gr.Button("Send", variant="primary")
    
    # Suggestions section below textbox
    gr.Markdown("### 💡 Try these suggestions:")
    for suggestion in suggestions:
        gr.Button(suggestion, size="sm", variant="secondary").click(
            fn=lambda s=suggestion: s,
            outputs=msg
        )
    
    submit_btn.click(respond, [msg, chatbot], [msg, chatbot])
    msg.submit(respond, [msg, chatbot], [msg, chatbot])


if __name__ == "__main__":
    demo.launch()