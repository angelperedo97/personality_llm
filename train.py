# train_lora_persona.py

import argparse
import os
from dataclasses import dataclass
from typing import Dict, Any

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    Trainer,
)
from peft import LoraConfig, get_peft_model
from transformers import BitsAndBytesConfig

# -------------------------
# Config
# -------------------------

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DATASET_NAME = "Fatima0923/Automated-Personality-Prediction"

PERSONA_CONFIGS = {
    0: {
        "name": "Sunny Extrovert",
        "description": "Very outgoing, friendly, low anxiety.",
        # high extraversion, high agreeableness, low neuroticism
        "filters": {
            "extraversion_min": 70,
            "agreeableness_min": 60,
            "neuroticism_max": 40,
        },
    },
    1: {
        "name": "Analytical Introvert",
        "description": "Quiet, analytical, focused, nerdy.",
        # high openness, high conscientiousness, low extraversion
        "filters": {
            "openness_min": 70,
            "conscientiousness_min": 70,
            "extraversion_max": 40,
        },
    },
    2: {
        "name": "Dramatic Worrier",
        "description": "Emotional, intense, anxious, low agreeableness.",
        # high neuroticism, low agreeableness
        "filters": {
            "neuroticism_min": 70,
            "agreeableness_max": 40,
        },
    },
}


# -------------------------
# Dataset utilities
# -------------------------

def filter_persona(example, persona_id: int) -> bool:
    cfg = PERSONA_CONFIGS[persona_id]["filters"]

    def ge(col, v):
        return example[col] >= v

    def le(col, v):
        return example[col] <= v

    ok = True
    if "extraversion_min" in cfg:
        ok &= ge("extraversion", cfg["extraversion_min"])
    if "extraversion_max" in cfg:
        ok &= le("extraversion", cfg["extraversion_max"])
    if "agreeableness_min" in cfg:
        ok &= ge("agreeableness", cfg["agreeableness_min"])
    if "agreeableness_max" in cfg:
        ok &= le("agreeableness", cfg["agreeableness_max"])
    if "openness_min" in cfg:
        ok &= ge("openness", cfg["openness_min"])
    if "openness_max" in cfg:
        ok &= le("openness", cfg["openness_max"])
    if "conscientiousness_min" in cfg:
        ok &= ge("conscientiousness", cfg["conscientiousness_min"])
    if "conscientiousness_max" in cfg:
        ok &= le("conscientiousness", cfg["conscientiousness_max"])
    if "neuroticism_min" in cfg:
        ok &= ge("neuroticism", cfg["neuroticism_min"])
    if "neuroticism_max" in cfg:
        ok &= le("neuroticism", cfg["neuroticism_max"])

    return bool(ok)


def load_persona_dataset(tokenizer, persona_id: int, max_length: int = 256):
    """
    Unsupervised SFT-style: we just train the LM to model persona-style text.
    """
    ds = load_dataset(DATASET_NAME)

    # Use train split; you can also mix in validation if needed.
    train_ds = ds["train"]
    val_ds = ds["validation"]

    train_ds = train_ds.filter(lambda ex: filter_persona(ex, persona_id))
    val_ds = val_ds.filter(lambda ex: filter_persona(ex, persona_id))

    print(f"Persona {persona_id}: train={len(train_ds)}, val={len(val_ds)}")

    def tokenize_fn(batch):
        # Simple LM objective: text -> input_ids, labels = input_ids
        texts = batch["text"]
        # Add a light persona hint in front to reinforce style:
        persona_name = PERSONA_CONFIGS[persona_id]["name"]
        prefix = f"[PERSONA: {persona_name}] "
        texts = [prefix + t for t in texts]

        enc = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        enc["labels"] = enc["input_ids"].copy()
        return enc

    train_tok = train_ds.map(tokenize_fn, batched=True, remove_columns=train_ds.column_names)
    val_tok = val_ds.map(tokenize_fn, batched=True, remove_columns=val_ds.column_names)

    train_tok.set_format(type="torch")
    val_tok.set_format(type="torch")

    return train_tok, val_tok


# -------------------------
# Training
# -------------------------

def create_model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    # LoRA config
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


@dataclass
class Args:
    persona_id: int = 0
    output_dir: str = "./lora_persona_0"
    num_epochs: int = 3
    batch_size: int = 8
    lr: float = 2e-4
    max_length: int = 256


def train_persona_lora(args: Args):
    persona_cfg = PERSONA_CONFIGS[args.persona_id]
    print(f"Training persona {args.persona_id}: {persona_cfg['name']}")
    print("Description:", persona_cfg["description"])

    model, tokenizer = create_model_and_tokenizer()
    train_ds, val_ds = load_persona_dataset(tokenizer, args.persona_id, max_length=args.max_length)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.num_epochs,
        learning_rate=args.lr,
        logging_steps=50,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        gradient_accumulation_steps=1,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
    )

    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved LoRA adapter for persona {args.persona_id} to {args.output_dir}")


def parse_args() -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona_id", type=int, default=0, help="0, 1, or 2")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_length", type=int, default=256)

    cli = parser.parse_args()

    if cli.output_dir is None:
        cli.output_dir = f"./lora_persona_{cli.persona_id}"

    return Args(
        persona_id=cli.persona_id,
        output_dir=cli.output_dir,
        num_epochs=cli.num_epochs,
        batch_size=cli.batch_size,
        lr=cli.lr,
        max_length=cli.max_length,
    )


if __name__ == "__main__":
    args = parse_args()
    train_persona_lora(args)
