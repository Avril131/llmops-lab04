"""Training pipeline for the LoRA adapter."""

from pathlib import Path

from .config import get_training_config
from .data import load_dataset, tokenize_dataset
from .model import load_base_model, load_tokenizer, prepare_model_for_training


def create_trainer(model, tokenizer, train_dataset, training_config):
    """Create a deterministic, CPU-compatible small training run."""
    from transformers import Trainer, TrainingArguments

    args = TrainingArguments(
        output_dir=training_config["output_dir"],
        num_train_epochs=training_config["num_epochs"],
        learning_rate=training_config["learning_rate"],
        per_device_train_batch_size=2,
        logging_steps=1, save_strategy="no", report_to=[], seed=42,
        use_cpu=True,
    )
    return Trainer(
        model=model, args=args, tokenizer=tokenizer, train_dataset=train_dataset
    )


def train_model():
    """Load data, train a LoRA model, and save adapter and tokenizer."""
    from transformers import set_seed

    set_seed(42)
    settings = get_training_config()
    tokenizer = load_tokenizer(settings["model_name"])
    dataset = tokenize_dataset(load_dataset(settings["train_path"]), tokenizer)
    model = prepare_model_for_training(load_base_model(settings["model_name"]))
    trainer = create_trainer(model, tokenizer, dataset, settings)
    trainer.train()
    output_dir = save_model(model, settings["output_dir"])
    tokenizer.save_pretrained(output_dir)
    return output_dir


def save_model(model, output_dir):
    """Save adapter artifacts; the pipeline also saves its tokenizer."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path))
    return str(path)


if __name__ == "__main__":
    train_model()
