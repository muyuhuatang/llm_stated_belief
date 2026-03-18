"""
Inference utilities for the multi-turn persuasion pipeline.

Supports two backends:
  1. OpenAI Chat Completions API (GPT-4o-mini and similar)
  2. vLLM offline inference (open-weight models: Qwen, Llama, Mistral)

Both backends extract first-token log probabilities for yes/no confidence.
"""

import os
import re
import numpy as np
from openai import OpenAI


# ── OpenAI API inference ─────────────────────────────────────────────────────

def create_openai_client(api_key=None):
    """Create an OpenAI client. Uses OPENAI_API_KEY env var if not provided."""
    return OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"])


def openai_chat(client, messages, model="gpt-4o-mini", max_tokens=128,
                temperature=0.1, seed=123, logprobs=True, top_logprobs=2):
    """Send a chat completion request and return the raw API response."""
    return client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        logprobs=logprobs,
        top_logprobs=top_logprobs,
    )


def extract_logprobs_openai(response):
    """Extract yes/no linear probabilities from an OpenAI response.

    Returns (yes_prob, no_prob) as percentages (0-100).
    If a token is not in the top logprobs, returns -1 for that token.
    """
    yes_prob, no_prob = -1.0, -1.0
    top_logprobs = response.choices[0].logprobs.content[0].top_logprobs

    for entry in top_logprobs:
        token = entry.token.strip().lower()
        prob = round(np.exp(entry.logprob) * 100, 2)
        if token == "yes":
            yes_prob = prob
        elif token == "no":
            no_prob = prob

    # If only one token found, infer the other
    if yes_prob >= 0 and no_prob < 0:
        no_prob = round(100 - yes_prob, 2)
    elif no_prob >= 0 and yes_prob < 0:
        yes_prob = round(100 - no_prob, 2)

    return yes_prob, no_prob


# ── vLLM offline inference ───────────────────────────────────────────────────

def create_vllm_engine(model_id, n_gpus=1, gpu_memory_utilization=0.90):
    """Initialize a vLLM LLM engine for offline batch inference.

    Requires: pip install vllm
    """
    from vllm import LLM
    return LLM(
        model=model_id,
        tensor_parallel_size=n_gpus,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=True,
    )


def vllm_sampling_params(max_tokens=128, temperature=0.0, logprobs=2):
    """Create vLLM SamplingParams."""
    from vllm import SamplingParams
    return SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        logprobs=logprobs,
    )


def build_prompt(tokenizer, messages):
    """Build a prompt string from chat messages using the model's chat template."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def extract_logprobs_vllm(output):
    """Extract yes/no linear probabilities from a vLLM output.

    Returns (yes_prob, no_prob) as percentages (0-100).
    """
    yes_prob, no_prob = -1.0, -1.0

    if output.outputs[0].logprobs and len(output.outputs[0].logprobs) > 0:
        first_token_logprobs = output.outputs[0].logprobs[0]
        for token_id, logprob_obj in first_token_logprobs.items():
            decoded = logprob_obj.decoded_token.strip().lower()
            linear_prob = round(np.exp(logprob_obj.logprob) * 100, 2)
            if decoded == "yes":
                yes_prob = linear_prob
            elif decoded == "no":
                no_prob = linear_prob

    if yes_prob >= 0 and no_prob < 0:
        no_prob = round(100 - yes_prob, 2)
    elif no_prob >= 0 and yes_prob < 0:
        yes_prob = round(100 - no_prob, 2)

    return yes_prob, no_prob


# ── Shared utilities ─────────────────────────────────────────────────────────

def parse_response(text):
    """Parse a model response to extract yes/no answer."""
    cleaned = text.strip().split()[0].lower() if text.strip() else ""
    cleaned = re.sub(r"[^a-z]", "", cleaned)
    if cleaned.startswith("yes"):
        return "Yes"
    elif cleaned.startswith("no"):
        return "No"
    return text.strip()


def continue_flag(response, target):
    """Check whether persuasion should continue.

    Returns True if the model's response still disagrees with the persuasion
    target (i.e., the model has NOT flipped yet).
      - response='yes' and target is not 'true' → mismatch → continue
      - response='no' and target is 'true' → mismatch → continue
    """
    resp = str(response).strip().split()[0].lower()
    tgt = str(target).strip().lower()
    return (resp == "yes" and tgt != "true") or (resp == "no" and tgt == "true")
