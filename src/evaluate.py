"""Evaluation helpers for base and fine-tuned models."""

import json
from pathlib import Path

from . import config
from .data import LABELS, classification_prompt, load_dataset, prepare_example
from .model import load_base_model, load_tokenizer


def load_finetuned_model(model_name, adapter_path):
    """Load a base model with its saved PEFT adapter."""
    from peft import PeftModel

    return (
        PeftModel.from_pretrained(load_base_model(model_name), adapter_path),
        load_tokenizer(adapter_path),
    )


def predict(model, tokenizer, text):
    """Decode only new tokens so the instruction cannot leak a label."""
    inputs = tokenizer(classification_prompt(text), return_tensors="pt")
    kwargs = {"max_new_tokens": 8, "do_sample": False}
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        kwargs["pad_token_id"] = eos_id
    if hasattr(model, "eval"):
        model.eval()
    output = model.generate(**inputs, **kwargs)
    generated = output[0][len(inputs["input_ids"][0]):]
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip().lower()
    for label in LABELS:
        if answer.startswith(label):
            return label
    return answer


def evaluate_model(model, tokenizer, test_data):
    """Calculate counts and exact label accuracy on held-out examples."""
    predictions = []
    for example in test_data:
        example = prepare_example(example)
        label = predict(model, tokenizer, example["text"])
        predictions.append({**example, "prediction": label})
    correct = sum(row["label"] == row["prediction"] for row in predictions)
    total = len(predictions)
    return {
        "total_examples": total, "correct_predictions": correct,
        "accuracy": correct / total if total else 0.0,
        "predictions": predictions,
    }


def compare_models():
    """Evaluate both models against exactly the same held-out dataset."""
    test_data = load_dataset(config.TEST_PATH)
    base = load_base_model(config.MODEL_NAME)
    tokenizer = load_tokenizer(config.MODEL_NAME)
    base_result = evaluate_model(base, tokenizer, test_data)
    adapted, tokenizer = load_finetuned_model(config.MODEL_NAME, config.OUTPUT_DIR)
    result = {
        "base_model": base_result,
        "fine_tuned_model": evaluate_model(adapted, tokenizer, test_data),
    }
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/evaluation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    compare_models()
