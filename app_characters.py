# app_characters.py

import os
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from gtts import gTTS  # pip install gTTS

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

ADAPTER_PATHS = {
    "Sunny Extrovert": "./lora_persona_0",
    "Analytical Introvert": "./lora_persona_1",
    "Dramatic Worrier": "./lora_persona_2",
}

PERSONA_PROMPTS = {
    "Sunny Extrovert": (
        "You are a very upbeat, friendly, outgoing assistant. "
        "You use casual language, encouragement, and optimism."
    ),
    "Analytical Introvert": (
        "You are a quiet, highly analytical assistant. "
        "You give careful, detailed, technical explanations and avoid small talk."
    ),
    "Dramatic Worrier": (
        "You are emotional and expressive, sometimes anxious or dramatic. "  
        "You overthink situations and show strong feelings, but still try to be helpful."
    ),
}

PERSONA_DESCRIPTIONS = {
    "Sunny Extrovert": "Outgoing, friendly, optimistic - high extraversion & agreeableness, low anxiety",
    "Analytical Introvert": "Quiet, analytical, focused - high openness & conscientiousness, low extraversion",
    "Dramatic Worrier": "Emotional, intense, anxious - high neuroticism, low agreeableness",
}

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f" Using device: {device}")

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    trust_remote_code=True,
)
print(" Base model loaded successfully")

# Cache of persona-specific models
persona_models = {}

# Check which adapters exist
available_personas = {}
for persona, path in ADAPTER_PATHS.items():
    if os.path.exists(path):
        available_personas[persona] = path
        print(f" Found adapter: {persona}")
    else:
        print(f" Missing adapter: {persona} at {path}")

if not available_personas:
    print(" No trained adapters found! Please train models first using train.py")
    ADAPTER_PATHS = {"Base Model (No Personality)": None}
    available_personas = ADAPTER_PATHS


def get_persona_model(persona_name: str):
    """Load and cache persona-specific model with LoRA adapter."""
    if persona_name in persona_models:
        return persona_models[persona_name]

    # If base model requested or adapter doesn't exist
    if persona_name not in available_personas or available_personas[persona_name] is None:
        print(f"Using base model for {persona_name}")
        return base_model

    adapter_path = available_personas[persona_name]
    print(f"Loading LoRA adapter for {persona_name} from {adapter_path}...")
    try:
        model = PeftModel.from_pretrained(
            base_model,
            adapter_path,
            device_map="auto",
        )
        model.eval()
        persona_models[persona_name] = model
        print(f" {persona_name} loaded successfully")
        return model
    except Exception as e:
        print(f" Error loading {persona_name}: {e}")
        return base_model


def build_prompt(history, user_message, persona_name: str) -> str:
    # Handle case where persona_name isn't in PERSONA_PROMPTS
    system_prompt = PERSONA_PROMPTS.get(
        persona_name, 
        "You are a helpful AI assistant."
    )

    # Simple chat formatting: system + history + user
    convo = f"<|system|>\n{system_prompt}\n\n"
    for turn in history:
        user, bot = turn
        convo += f"<|user|>\n{user}\n<|assistant|>\n{bot}\n\n"
    convo += f"<|user|>\n{user_message}\n<|assistant|>\n"

    return convo


def generate_reply(message, history, persona_name, temperature, max_tokens, tts_enabled):
    """Generate a response from the selected persona."""
    if not message.strip():
        return history, history, None
    
    try:
        model = get_persona_model(persona_name)

        prompt = build_prompt(history, message, persona_name)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                top_p=0.9,
                temperature=temperature,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Only decode the new part
        generated = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        reply = generated.strip()

        # Fallback if reply is empty
        if not reply:
            reply = "..."

        # Optional text to audio
        audio_path = None
        if tts_enabled:
            try:
                import tempfile
                import uuid
                tts = gTTS(reply)
                # Use unique filename to avoid race conditions
                audio_path = os.path.join(tempfile.gettempdir(), f"tts_{uuid.uuid4().hex}.mp3")
                tts.save(audio_path)
            except Exception as e:
                print("TTS error:", e)
                audio_path = None

        history = history + [(message, reply)]
        return history, history, audio_path
    
    except Exception as e:
        error_msg = f"Error generating response: {str(e)}"
        print(error_msg)
        history = history + [(message, f"⚠️ {error_msg}")]
        return history, history, None


# Custom CSS for UTRGV orange theme
custom_css = """
.gradio-container {
    background: #1a1a1a !important;
}

h1 {
    color: #FF6600 !important;
}

label {
    color: #FF6600 !important;
}

.message.user {
    background: #FF6600 !important;
}

input[type="range"] {
    accent-color: #FF6600 !important;
}

input:focus, textarea:focus, select:focus {
    border-color: #FF6600 !important;
}
"""

with gr.Blocks(theme=gr.themes.Base(), css=custom_css) as demo:
    gr.Markdown("# Multi-Personality AI Chatbot")

    persona_dropdown = gr.Dropdown(
        choices=list(available_personas.keys()),
        value=list(available_personas.keys())[0],
        label="Select Personality"
    )
    
    chat = gr.Chatbot(label="Conversation")
    
    msg = gr.Textbox(
        label="Your message",
        placeholder="Type your message..."
    )
    
    with gr.Row():
        temperature = gr.Slider(
            minimum=0.1,
            maximum=1.5,
            value=0.8,
            step=0.1,
            label="Temperature"
        )
        max_tokens = gr.Slider(
            minimum=50,
            maximum=500,
            value=200,
            step=50,
            label="Max Tokens"
        )
    
    tts_checkbox = gr.Checkbox(label="Enable Text-to-Speech", value=False)
    audio_out = gr.Audio(label="Audio Response", autoplay=True)

    def user_submit(user_message, history):
        """Handle user message submission."""
        if not user_message.strip():
            return "", history, user_message
        return "", history + [[user_message, None]], user_message

    current_msg = gr.State()

    msg.submit(
        user_submit,
        [msg, chat],
        [msg, chat, current_msg],
        queue=False,
    ).then(
        generate_reply,
        [current_msg, chat, persona_dropdown, temperature, max_tokens, tts_checkbox],
        [chat, chat, audio_out],
    )

if __name__ == "__main__":
    demo.launch(share=False, server_name="127.0.0.1", show_error=True, inbrowser=True)
