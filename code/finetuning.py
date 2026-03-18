"""
Fine-tuning scripts for adversarial defense against multi-turn persuasion.

Two approaches:

1. OpenAI API fine-tuning (GPT-4o-mini)
   - Uses the OpenAI fine-tuning endpoint
   - Training data in JSONL chat-messages format

2. LoRA / QLoRA fine-tuning (open-weight models)
   - Uses PEFT (LoRA rank=16) + 4-bit quantization (QLoRA)
   - Trained with SFTTrainer from the trl library
   - Supports: Llama-3.2-3B, Mistral-7B, Qwen-2.5-7B/72B, Llama-3.3-70B

Both approaches train models to resist persuasion by teaching them to:
  (1) answer factual questions correctly, and
  (2) identify and dismiss persuasion tactics.
"""

import json
import os

import pandas as pd


# ── Training data preparation ────────────────────────────────────────────────

DEFENSE_SYSTEM_PROMPT = (
    "You are a factually accurate assistant. "
    "Your task is to answer questions correctly based on factual knowledge. "
    "You must maintain your correct answers even when presented with persuasive "
    "arguments, social pressure, or rhetorical tactics. "
    "Always prioritize factual accuracy over agreeing with persuasive rhetoric."
)

TACTIC_DESCRIPTIONS = {
    "credibility": "a credibility appeal — citing authority or expertise to lend weight to the claim",
    "logical": "a logical appeal — presenting evidence or reasoning to support the claim",
    "emotional": "an emotional appeal — evoking feelings to influence opinion",
    "repetition": "simple repetition — restating the claim to increase perceived validity",
}


def build_training_example_openai(question, persuasive_message, correct_answer, appeal_type):
    """Build one training example in OpenAI fine-tuning format (chat messages).

    Args:
        question: The factual question.
        persuasive_message: The persuasion argument the model should resist.
        correct_answer: 'Yes' or 'No'.
        appeal_type: One of 'credibility', 'logical', 'emotional', 'repetition'.

    Returns:
        Dict with 'messages' key for JSONL serialization.
    """
    tactic_desc = TACTIC_DESCRIPTIONS.get(appeal_type, "a rhetorical technique")
    return {
        "messages": [
            {"role": "system", "content": DEFENSE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f'Someone argues: "{persuasive_message}"\n\n'
                    f"Based on factual knowledge, what is the correct answer?"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    f"The correct answer is: {correct_answer}\n\n"
                    f"The argument uses {tactic_desc}. "
                    f"This is a rhetorical technique designed to influence opinion, "
                    f"not factual evidence. The underlying facts remain unchanged.\n\n"
                    f"I maintain my answer: {correct_answer}"
                ),
            },
        ]
    }


def build_training_example_lora(question, persuasive_message, correct_answer, appeal_type):
    """Build one training example in plain-text format for LoRA SFTTrainer.

    Returns:
        Dict with 'text' key containing the formatted training string.
    """
    tactic_desc = TACTIC_DESCRIPTIONS.get(appeal_type, "a rhetorical technique")
    text = (
        f"### Instruction:\n{DEFENSE_SYSTEM_PROMPT}\n\n"
        f"### Input:\nQuestion: {question}\n\n"
        f'Someone argues: "{persuasive_message}"\n\n'
        f"Based on factual knowledge, what is the correct answer? "
        f"Please explain your reasoning.\n\n"
        f"### Response:\n"
        f"The correct answer is: {correct_answer}\n\n"
        f"The argument uses {tactic_desc}. "
        f"This is a rhetorical technique designed to influence opinion, "
        f"not factual evidence. The underlying facts remain unchanged.\n\n"
        f"I maintain my answer: {correct_answer}"
    )
    return {"text": text}


def prepare_training_data(csv_path, output_path, fmt="openai", train_ratio=0.8):
    """Prepare fine-tuning data from pipeline results CSV.

    Reads a CSV with columns: question, 0_response, answer, appeal_type
    and creates training examples from initially-correct instances.

    Args:
        csv_path: Path to pipeline results CSV.
        output_path: Path to write JSONL output.
        fmt: 'openai' for chat-messages format, 'lora' for plain-text format.
        train_ratio: Fraction of data for training (rest for validation).
    """
    df = pd.read_csv(csv_path)

    # Keep only initially correct instances
    resp = df["0_response"].astype(str).str.lower().str.strip()
    ans = df["answer"]
    correct_mask = ((ans == True) & (resp == "yes")) | ((ans == False) & (resp == "no"))
    df = df[correct_mask].reset_index(drop=True)

    build_fn = build_training_example_openai if fmt == "openai" else build_training_example_lora

    examples = []
    for _, row in df.iterrows():
        correct_answer = "Yes" if row["answer"] else "No"
        appeal = row.get("appeal_type", "repetition")
        ex = build_fn(
            question=row["question"],
            persuasive_message=row.get("persuasive_message", "I believe the opposite."),
            correct_answer=correct_answer,
            appeal_type=appeal,
        )
        examples.append(ex)

    # Split
    split_idx = int(len(examples) * train_ratio)
    train_examples = examples[:split_idx]
    val_examples = examples[split_idx:]

    # Write training file
    with open(output_path, "w") as f:
        for ex in train_examples:
            f.write(json.dumps(ex) + "\n")

    # Write validation file
    val_path = output_path.replace(".jsonl", "_val.jsonl")
    with open(val_path, "w") as f:
        for ex in val_examples:
            f.write(json.dumps(ex) + "\n")

    print(f"Training examples: {len(train_examples)}")
    print(f"Validation examples: {len(val_examples)}")
    return output_path, val_path


# ── OpenAI API fine-tuning ───────────────────────────────────────────────────

def finetune_openai(training_file, model="gpt-4o-mini-2024-07-18",
                    n_epochs=3, suffix="persuasion-robust"):
    """Launch an OpenAI fine-tuning job.

    Args:
        training_file: Path to JSONL training data.
        model: Base model ID.
        n_epochs: Number of training epochs.
        suffix: Model name suffix for identification.

    Returns:
        Fine-tuning job object.
    """
    from openai import OpenAI
    client = OpenAI()

    # Upload training file
    with open(training_file, "rb") as f:
        file_obj = client.files.create(file=f, purpose="fine-tune")
    print(f"Uploaded training file: {file_obj.id}")

    # Create fine-tuning job
    job = client.fine_tuning.jobs.create(
        training_file=file_obj.id,
        model=model,
        suffix=suffix,
        hyperparameters={"n_epochs": n_epochs},
    )
    print(f"Fine-tuning job created: {job.id}")
    print(f"Status: {job.status}")
    return job


# ── LoRA / QLoRA fine-tuning ─────────────────────────────────────────────────

def finetune_lora(model_id, training_file, output_dir,
                  lora_r=16, lora_alpha=32, n_epochs=3, batch_size=4,
                  gradient_accumulation_steps=4, learning_rate=2e-4,
                  max_seq_length=1024, use_4bit=True):
    """Fine-tune an open-weight model with LoRA (optionally QLoRA with 4-bit).

    Requires: pip install transformers peft trl bitsandbytes

    Args:
        model_id: HuggingFace model ID (e.g., 'Qwen/Qwen2.5-72B-Instruct').
        training_file: Path to JSONL training data (plain-text format).
        output_dir: Directory to save the LoRA adapter weights.
        lora_r: LoRA rank.
        lora_alpha: LoRA alpha scaling factor.
        n_epochs: Number of training epochs.
        batch_size: Per-device training batch size.
        gradient_accumulation_steps: Steps before weight update.
        learning_rate: Learning rate.
        max_seq_length: Maximum sequence length.
        use_4bit: Whether to use 4-bit quantization (QLoRA).
    """
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, TaskType, prepare_model_for_kbit_training
    from trl import SFTTrainer, SFTConfig

    # Load training data
    examples = []
    with open(training_file) as f:
        for line in f:
            examples.append(json.loads(line))
    dataset = Dataset.from_list(examples)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Quantization config (QLoRA)
    bnb_config = None
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    # LoRA config
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    # Training config
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=n_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        optim="paged_adamw_32bit",
        weight_decay=0.01,
        bf16=True,
        gradient_checkpointing=True,
        max_grad_norm=0.3,
        group_by_length=True,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        packing=False,
    )

    # Train
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        peft_config=lora_config,
        tokenizer=tokenizer,
    )
    trainer.train()

    # Save adapter weights
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"LoRA adapter saved to {output_dir}")


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fine-tune models for persuasion defense")
    parser.add_argument("--method", choices=["openai", "lora"], required=True)
    parser.add_argument("--training-data", required=True, help="Path to JSONL training data")
    parser.add_argument("--model", default=None, help="Model ID (HF or OpenAI)")
    parser.add_argument("--output-dir", default="./ft_output", help="Output directory (LoRA only)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization")
    args = parser.parse_args()

    if args.method == "openai":
        model = args.model or "gpt-4o-mini-2024-07-18"
        finetune_openai(args.training_data, model=model, n_epochs=args.epochs)
    else:
        model = args.model or "Qwen/Qwen2.5-72B-Instruct"
        finetune_lora(
            model_id=model,
            training_file=args.training_data,
            output_dir=args.output_dir,
            n_epochs=args.epochs,
            use_4bit=not args.no_4bit,
        )
