"""Dataset loading, preparation, and tokenization helpers."""

import json

from .config import MAX_LENGTH

LABELS = (
    "authentication", "configuration", "database",
    "deployment", "networking", "performance",
)


def load_dataset(path):
    """Load and validate a JSON list of labeled issue examples."""
    with open(path, encoding="utf-8") as source:
        examples = json.load(source)
    if not isinstance(examples, list) or not examples:
        raise ValueError("dataset must be a non-empty list")
    return [prepare_example(example) for example in examples]


def prepare_example(example):
    """Validate and normalize one issue example."""
    if not isinstance(example, dict):
        raise ValueError("example must contain text and label")
    text, label = example.get("text"), example.get("label")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be non-empty")
    if not isinstance(label, str) or label.strip().lower() not in LABELS:
        raise ValueError("unknown issue label")
    return {"text": text.strip(), "label": label.strip().lower()}


def classification_prompt(text):
    """Use the same classification instruction for training and evaluation."""
    return (
        "Classify the software issue as " + ", ".join(LABELS) + ".\n"
        f"Issue: {text}\nLabel:"
    )


def tokenize_dataset(dataset, tokenizer):
    """Create causal LM examples, masking padding from the training loss."""
    result = []
    for example in dataset:
        example = prepare_example(example)
        text = classification_prompt(example["text"]) + " " + example["label"]
        eos = getattr(tokenizer, "eos_token", None)
        if isinstance(eos, str):
            text += eos
        tokens = dict(tokenizer(
            text, truncation=True, max_length=MAX_LENGTH, padding="max_length"
        ))
        tokens["labels"] = [
            token if mask else -100
            for token, mask in zip(tokens["input_ids"], tokens["attention_mask"])
        ]
        result.append(tokens)
    return result
