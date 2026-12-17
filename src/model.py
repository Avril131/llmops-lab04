"""Base model and LoRA preparation helpers."""


def load_tokenizer(model_name):
    """Load a tokenizer and enable fixed-length padding."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if hasattr(tokenizer, "pad_token") and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(model_name):
    """Load the instructor-selected causal language model."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_name)


def create_lora_config():
    """Adapt GPT-2 attention projections with a small rank-eight adapter."""
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["c_attn"], fan_in_fan_out=True,
        bias="none", task_type=TaskType.CAUSAL_LM,
    )


def prepare_model_for_training(model):
    """Wrap the base model in PEFT; only adapter parameters are trained."""
    from peft import get_peft_model

    result = get_peft_model(model, create_lora_config())
    result.is_prepared = True
    return result
