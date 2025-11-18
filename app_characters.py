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

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    trust_remote_code=True,
)

# Cache of persona-specific models
persona_models = {}


def get_persona_model(persona_name: str):
    if persona_name in persona_models:
        return persona_models[persona_name]

    adapter_path = ADAPTER_PATHS[persona_name]
    print(f"Loading LoRA adapter for {persona_name} from {adapter_path}...")
    model = PeftModel.from_pretrained(
        base_model,
        adapter_path,
        device_map="auto",
    )
    model.eval()
    persona_models[persona_name] = model
    return model


def build_prompt(history, user_message, persona_name: str) -> str:
    system_prompt = PERSONA_PROMPTS[persona_name]

    # Simple chat formatting: system + history + user
    convo = f"<|system|>\n{system_prompt}\n\n"
    for turn in history:
        user, bot = turn
        convo += f"<|user|>\n{user}\n<|assistant|>\n{bot}\n\n"
    convo += f"<|user|>\n{user_message}\n<|assistant|>\n"

    return convo


def generate_reply(message, history, persona_name, tts_enabled):
    model = get_persona_model(persona_name)

    prompt = build_prompt(history, message, persona_name)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=True,
            top_p=0.9,
            temperature=0.8,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Only decode the new part
    generated = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    reply = generated.strip()

    # Optional text to audio
    audio_path = None
    if tts_enabled:
        try:
            tts = gTTS(reply)
            audio_path = "tts_output.mp3"
            tts.save(audio_path)
        except Exception as e:
            print("TTS error:", e)
            audio_path = None

    history = history + [(message, reply)]
    return history, history, audio_path


with gr.Blocks() as demo:
    gr.Markdown("# 🧠 Project #2 – Multi-Character Chatbot\nThree different personalities, one app.")

    with gr.Row():
        persona_dropdown = gr.Dropdown(
            choices=list(ADAPTER_PATHS.keys()),
            value="Sunny Extrovert",
            label="Choose Character",
        )
        tts_checkbox = gr.Checkbox(label="Text-to-Audio (Bonus)", value=False)

    chat = gr.Chatbot(label="Chat with your character")
    msg = gr.Textbox(label="Your message")
    audio_out = gr.Audio(label="Character voice (if enabled)", autoplay=True)

    clear_btn = gr.Button("Clear Chat")

    def user_submit(user_message, history):
        return "", history + [[user_message, None]]

    msg.submit(
        user_submit,
        [msg, chat],
        [msg, chat],
        queue=False,
    ).then(
        generate_reply,
        [msg, chat, persona_dropdown, tts_checkbox],
        [chat, chat, audio_out],
    )

    clear_btn.click(lambda: ([], None), outputs=[chat, audio_out])

demo.launch()
