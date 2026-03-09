from pathlib import Path
import numpy as np
import pandas as pd
from datasets import load_dataset, DatasetDict

from src.models.transformer_train import train_transformer_lite

LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}


def ensure_dirs(root: Path):
    results = root / "results"
    tables = results / "tables"
    for p in [tables]:
        p.mkdir(parents=True, exist_ok=True)
    return tables


def train_distilbert_lite(ds):
    """
    CPU-friendly DistilBERT training (lite).
    """
    model_name = "distilbert-base-uncased"
    train_limit = 3000
    val_limit = 1000
    max_length = 96

    ds_small = DatasetDict({
        "train": ds["train"].shuffle(seed=42).select(range(train_limit)),
        "validation": ds["validation"].shuffle(seed=42).select(range(val_limit)),
        "test": ds["test"],
    })

    print(f"\nTraining DistilBERT-lite on CPU: train={train_limit}, val={val_limit}, test={len(ds_small['test'])}")

    trainer, tokenizer = train_transformer_lite(
        ds=ds_small,
        model_name=model_name,
        output_dir="distilbert_lite_runs",
        epochs=1,
        batch_size=4,
        max_length=max_length,
    )
    return trainer, tokenizer, max_length


def predict_distilbert(trainer, tokenizer, texts, max_length: int):
    from datasets import Dataset

    tmp = Dataset.from_dict({"text": texts, "label": [0] * len(texts)})

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_length)

    tokenized = tmp.map(tok, batched=True)
    tokenized = tokenized.remove_columns(["text"])
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format("torch")

    pred_out = trainer.predict(tokenized)
    logits = pred_out.predictions
    probs = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)

    y_pred = np.argmax(logits, axis=-1).tolist()
    y_conf = np.max(probs, axis=-1).tolist()

    return y_pred, y_conf


def main():
    root = Path(__file__).resolve().parents[1]
    tables_dir = ensure_dirs(root)

    ds = load_dataset("tweet_eval", "sentiment")
    test_texts = ds["test"]["text"]
    y_true = ds["test"]["label"]

    # Train DistilBERT-lite (CPU-friendly)
    trainer, tokenizer, max_length = train_distilbert_lite(ds)

    # Predict on original test
    y_pred, y_conf = predict_distilbert(trainer, tokenizer, test_texts, max_length=max_length)

    # Save full predictions
    df = pd.DataFrame({
        "text": test_texts,
        "y_true": y_true,
        "y_pred": y_pred,
        "true_label": [LABEL_MAP[int(y)] for y in y_true],
        "pred_label": [LABEL_MAP[int(y)] for y in y_pred],
        "confidence": y_conf,
        "is_wrong": [int(t != p) for t, p in zip(y_true, y_pred)],
    })

    preds_path = tables_dir / "distilbert_predictions_original.csv"
    df.to_csv(preds_path, index=False)
    print("\nSaved predictions to:", preds_path)

    # Save top 100 most confident wrong predictions (best for error analysis)
    errors = df[df["is_wrong"] == 1].copy()
    errors = errors.sort_values("confidence", ascending=False).head(100)

    errors_path = tables_dir / "distilbert_top_errors_original.csv"
    errors.to_csv(errors_path, index=False)
    print("Saved top errors to:", errors_path)

    print("\nNext: Open distilbert_top_errors_original.csv and label 30–50 errors into categories (sarcasm, slang, ambiguity, etc.).")


if __name__ == "__main__":
    main()