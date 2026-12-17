# LLMOps Assignment 2: ModelOps

A complete LoRA workflow using the instructor-selected sshleifer/tiny-gpt2 model.

## Reproduce

Use Python 3.11 and a virtual environment, then run:

```bash
make install
make test
make lint
make check
make train
make evaluate
```

CPU training uses seed 42, the original six training examples, one epoch, learning rate 0.0002, batch size 2, maximum length 128, and LoRA rank 8 / alpha 16 / dropout 0.05 on c_attn. Base weights remain frozen. Padding is masked from the loss. Training and evaluation share a six-category classification prompt.

Tests use mocks. Starter fake TrainingArguments binding was fixed, and evaluation now checks exact counts using controlled predictions rather than an empty fake model.

## Measured Evaluation Report

[Successful checks, training and evaluation](https://github.com/Avril131/llmops-lab04/actions/runs/50166628617)

| Model | Correct / test examples | Accuracy |
| --- | --- | --- |
| Base | 0 / 6 | 0% |
| LoRA fine-tuned | 0 / 6 | 0% |

Training completed three optimizer steps; mean training loss was 10.820514. Both models generated repeated words such as "stairs" instead of valid labels.

1. **Did fine-tuning improve results?** No. Accuracy remained 0%; a small loss change did not produce useful predictions.
2. **Difficult examples:** All six held-out examples failed: performance, authentication, database, networking, deployment and configuration. The failure was broader than a single ambiguous example.
3. **Training-data effect:** One example per class and only three optimizer updates give too little supervision for this tiny general causal model to learn classification and the requested output format.
4. **Dataset changes:** Add varied, balanced examples per class, paraphrases and ambiguous cases. Define consistent labels, remove duplicates, and maintain separate train, validation and test sets. Tune settings using validation data.
5. **Limitations:** Extremely small model and datasets, one seed and epoch, and unconstrained generation. Invalid non-label output is counted as incorrect. This demonstrates a reproducible ModelOps pipeline, not a useful incident classifier. The instructor-selected model was retained.

## Saved artifacts

Training saves adapter and tokenizer to artifacts/model; evaluation saves aggregate scores and per-example predictions to artifacts/evaluation.json.

[Download actual model-and-evaluation outputs](https://github.com/Avril131/llmops-lab04/actions/runs/50166628617/artifacts/17169390394). Actions artifacts have a retention period; download them for long-term use. Each push runs Ruff, all 11 unit tests, real training, evaluation and artifact upload.

## AI assistance

ChatGPT/Codex assisted with implementation and debugging. Code was reviewed against the tests and validated by the real training and evaluation workflow.
