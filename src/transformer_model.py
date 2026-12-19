"""
transformer_model.py

Fine-tunes a pretrained DistilBERT model for binary sentiment classification.

The best epoch is chosen on a validation split. The test set is scored once,
after training, with the selected checkpoint.

Requires internet access to download the pretrained weights from
huggingface.co, and ideally a GPU: see notebooks/train_distilbert_colab.ipynb.

Usage:
    python src/transformer_model.py --source imdb --epochs 2
    python src/transformer_model.py --source twitter --epochs 3
    python src/transformer_model.py --source sample --epochs 3   # quick smoke test
"""

import argparse
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_loader import load_splits
from evaluate import RESULTS_DIR, compute_metrics, record_run

MODEL_NAME = "distilbert/distilbert-base-uncased"
# The API and predict.py load the IMDB model by default.
DEFAULT_MODEL_DIRS = {
    "imdb": "models/distilbert_sentiment",
    "twitter": "models/distilbert_twitter",
    "sample": "models/distilbert_sample",
}


def _trainer_metrics(eval_pred):
    logits, labels = eval_pred
    return compute_metrics(labels, np.argmax(logits, axis=-1))


def _softmax(logits):
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def train_transformer(source: str = "imdb", epochs: int = 2, batch_size: int = 16,
                      model_out_dir: str = None, max_length: int = 256, seed: int = 42,
                      model_name: str = MODEL_NAME, ckpt_dir: str = "outputs/transformer_ckpts",
                      run_test: bool = True, results_dir: str = RESULTS_DIR):
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
        Trainer, TrainingArguments, set_seed,
    )

    set_seed(seed)  # before the model is created: the classification head is random
    train_df, val_df, test_df = load_splits(source)
    print(f"Train: {len(train_df)} | Validation: {len(val_df)} | Test: {len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2,
        id2label={0: "negative", 1: "positive"}, label2id={"negative": 0, "positive": 1},
    )

    def to_dataset(df):
        ds = Dataset.from_pandas(df[["text", "label"]], preserve_index=False)
        return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=max_length),
                      batched=True, remove_columns=["text"])

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=ckpt_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size * 2,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            logging_steps=50,
            report_to="none",
            seed=seed,
            fp16=torch.cuda.is_available(),
        ),
        train_dataset=to_dataset(train_df),
        eval_dataset=to_dataset(val_df),  # selects the checkpoint; never the test set
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=_trainer_metrics,
    )

    trainer.train()
    val = trainer.evaluate()
    result = {"validation": {k: float(val[f"eval_{k}"]) for k in ("accuracy", "f1", "precision", "recall")}}
    print("Validation (selected checkpoint):", result["validation"])

    model_out_dir = model_out_dir or DEFAULT_MODEL_DIRS.get(source, "models/distilbert_custom")
    trainer.save_model(model_out_dir)
    tokenizer.save_pretrained(model_out_dir)
    print(f"Model saved to {model_out_dir}")

    # --- final evaluation: the only use of the test set ---
    if run_test:
        logits = trainer.predict(to_dataset(test_df)).predictions
        dataset = source if source in DEFAULT_MODEL_DIRS else "custom"
        run = record_run("transformer", dataset, test_df["text"], test_df["label"], _softmax(logits)[:, 1],
                         result["validation"],
                         config={"model_name": model_name, "epochs": epochs, "batch_size": batch_size,
                                 "max_length": max_length, "seed": seed,
                                 "n_train": len(train_df), "n_val": len(val_df)},
                         results_dir=results_dir)
        result["test"] = run["test"]
        print("Test:", result["test"])

    return trainer, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="imdb", help="'imdb', 'twitter', 'sample', or a CSV path")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--model-out-dir", default=None, help="default: one folder per dataset in models/")
    parser.add_argument("--skip-test", action="store_true", help="validation only; leaves the test set untouched")
    args = parser.parse_args()

    train_transformer(source=args.source, epochs=args.epochs, batch_size=args.batch_size,
                      max_length=args.max_length, model_out_dir=args.model_out_dir,
                      run_test=not args.skip_test)
