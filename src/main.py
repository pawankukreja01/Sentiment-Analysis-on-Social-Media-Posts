from pathlib import Path
import json
import numpy as np
from datasets import load_dataset

from src.eval.metrics import evaluate_and_save
from src.models.vader_baseline import vader_predict
from src.models.tfidf_lr import train_tfidf_lr
from src.models.transformer_train import train_transformer_lite

LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}


def ensure_dirs(root: Path):
    results = root / "results"
    tables = results / "tables"
    predictions = results / "predictions"
    figures = results / "figures"

    for p in [tables, predictions, figures]:
        p.mkdir(parents=True, exist_ok=True)

    return results, tables, predictions, figures


def print_split_stats(ds):
    print("\nSplits:", list(ds.keys()))
    for split in ds.keys():
        print(f"{split} size: {len(ds[split])}")

    def describe_split(name, split_data):
        labels = split_data["label"]
        counts = {}
        for y in labels:
            counts[y] = counts.get(y, 0) + 1

        print(f"\n{name} label counts:")
        for k in sorted(counts.keys()):
            print(f"  {k} ({LABEL_MAP.get(k,'?')}): {counts[k]}")

    describe_split("TRAIN", ds["train"])
    describe_split("VALIDATION", ds["validation"])
    describe_split("TEST", ds["test"])


def save_sample(ds, tables_dir: Path, n: int = 20, seed: int = 42):
    test_df = ds["test"].to_pandas()
    sample = test_df.sample(n, random_state=seed).copy()
    sample["label_name"] = sample["label"].map(LABEL_MAP)

    out_path = tables_dir / f"tweet_eval_sample_{n}.csv"
    sample.to_csv(out_path, index=False)
    print("\nSaved sample to:", out_path)


def run_dummy_baseline(ds, tables_dir: Path):
    y_true = ds["test"]["label"]
    y_pred = [1] * len(y_true)  # all neutral

    metrics_path, fig_path = evaluate_and_save(
        y_true=y_true,
        y_pred=y_pred,
        out_dir=tables_dir,
        prefix="dummy_all_neutral"
    )

    print("\nDummy baseline saved:")
    print("  Metrics:", metrics_path)
    print("  Confusion matrix:", fig_path)


def run_vader_baseline(ds, tables_dir: Path):
    val_texts = ds["validation"]["text"]
    val_true = ds["validation"]["label"]

    best_neg_th, best_pos_th = None, None
    best_f1 = -1.0

    neg_grid = [-0.2, -0.1, -0.05, -0.02]
    pos_grid = [0.02, 0.05, 0.1, 0.2]

    for neg_th in neg_grid:
        for pos_th in pos_grid:
            if neg_th >= pos_th:
                continue

            val_pred = vader_predict(val_texts, neg_th=neg_th, pos_th=pos_th)

            metrics_path, _ = evaluate_and_save(
                y_true=val_true,
                y_pred=val_pred,
                out_dir=tables_dir,
                prefix="vader_val_temp"
            )

            with open(metrics_path, "r") as f:
                m = json.load(f)

            macro_f1 = float(m["macro_f1"])
            if macro_f1 > best_f1:
                best_f1 = macro_f1
                best_neg_th, best_pos_th = neg_th, pos_th

    print(
        f"\nBest VADER thresholds from validation: "
        f"neg_th={best_neg_th}, pos_th={best_pos_th}, macro_f1={best_f1:.4f}"
    )

    test_texts = ds["test"]["text"]
    test_true = ds["test"]["label"]
    test_pred = vader_predict(test_texts, neg_th=best_neg_th, pos_th=best_pos_th)

    metrics_path, fig_path = evaluate_and_save(
        y_true=test_true,
        y_pred=test_pred,
        out_dir=tables_dir,
        prefix="vader_test"
    )

    print("\nVADER test results saved:")
    print("  Metrics:", metrics_path)
    print("  Confusion matrix:", fig_path)


def run_tfidf_lr_baseline(ds, tables_dir: Path):
    train_texts = ds["train"]["text"]
    train_labels = ds["train"]["label"]

    val_texts = ds["validation"]["text"]
    val_labels = ds["validation"]["label"]

    best_cfg = None
    best_f1 = -1.0

    ngram_grid = [(1, 1), (1, 2)]
    maxfeat_grid = [30000, 50000]
    C_grid = [0.5, 1.0, 2.0, 4.0]

    for ngram_range in ngram_grid:
        for max_features in maxfeat_grid:
            for C in C_grid:
                model = train_tfidf_lr(
                    train_texts, train_labels,
                    ngram_range=ngram_range,
                    max_features=max_features,
                    C=C
                )

                val_pred = model.predict(val_texts).tolist()

                metrics_path, _ = evaluate_and_save(
                    y_true=val_labels,
                    y_pred=val_pred,
                    out_dir=tables_dir,
                    prefix="tfidf_lr_val_temp"
                )

                with open(metrics_path, "r") as f:
                    m = json.load(f)
                macro_f1 = float(m["macro_f1"])

                if macro_f1 > best_f1:
                    best_f1 = macro_f1
                    best_cfg = (ngram_range, max_features, C)

    ngram_range, max_features, C = best_cfg
    print(
        f"\nBest TF-IDF+LR from validation: "
        f"ngram_range={ngram_range}, max_features={max_features}, C={C}, macro_f1={best_f1:.4f}"
    )

    best_model = train_tfidf_lr(
        train_texts, train_labels,
        ngram_range=ngram_range,
        max_features=max_features,
        C=C
    )

    test_texts = ds["test"]["text"]
    test_true = ds["test"]["label"]
    test_pred = best_model.predict(test_texts).tolist()

    metrics_path, fig_path = evaluate_and_save(
        y_true=test_true,
        y_pred=test_pred,
        out_dir=tables_dir,
        prefix="tfidf_lr_test"
    )

    print("\nTF-IDF + LR test results saved:")
    print("  Metrics:", metrics_path)
    print("  Confusion matrix:", fig_path)


def run_distilbert_lite(ds, tables_dir: Path):
    """
    CPU-friendly DistilBERT fine-tuning:
    - 1 epoch
    - batch size 4
    - max_length 96
    - train subset to reduce runtime
    """
    model_name = "distilbert-base-uncased"

    # IMPORTANT: limit training data for CPU-only device
    train_limit = 3000
    val_limit = 1000

    ds_small = {
        "train": ds["train"].shuffle(seed=42).select(range(train_limit)),
        "validation": ds["validation"].shuffle(seed=42).select(range(val_limit)),
        "test": ds["test"],  # keep full test for fair comparison
    }

    # HuggingFace Trainer expects DatasetDict
    from datasets import DatasetDict
    ds_small = DatasetDict(ds_small)

    print(f"\nTraining DistilBERT (lite) on CPU: train={train_limit}, val={val_limit}, test={len(ds_small['test'])}")

    trainer, _ = train_transformer_lite(
        ds=ds_small,
        model_name=model_name,
        output_dir=str(tables_dir / "distilbert_lite_runs"),
        epochs=1,
        batch_size=4,
        max_length=96
    )

    # Evaluate on full test and save using your evaluate_and_save
    test_texts = ds_small["test"]["text"]
    test_true = ds_small["test"]["label"]

    # Tokenize for prediction inside trainer pipeline:
    # easiest is to create a tokenized dataset with the same helper
    # We'll reuse the trainer to predict by building a tokenized test set quickly.
    # (Trainer.predict expects tokenized format)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=96)

    tokenized_test = ds_small["test"].map(tok, batched=True)
    tokenized_test = tokenized_test.remove_columns(["text"])
    tokenized_test = tokenized_test.rename_column("label", "labels")
    tokenized_test.set_format("torch")

    preds_output = trainer.predict(tokenized_test)
    logits = preds_output.predictions
    y_pred = np.argmax(logits, axis=-1).tolist()

    metrics_path, fig_path = evaluate_and_save(
        y_true=test_true,
        y_pred=y_pred,
        out_dir=tables_dir,
        prefix="distilbert_lite_test"
    )

    print("\nDistilBERT (lite) test results saved:")
    print("  Metrics:", metrics_path)
    print("  Confusion matrix:", fig_path)


def main():
    root = Path(__file__).resolve().parents[1]
    print("Project root:", root)

    _, tables_dir, _, _ = ensure_dirs(root)

    ds = load_dataset("tweet_eval", "sentiment")

    print_split_stats(ds)
    save_sample(ds, tables_dir, n=20, seed=42)

    run_dummy_baseline(ds, tables_dir)
    run_vader_baseline(ds, tables_dir)
    run_tfidf_lr_baseline(ds, tables_dir)

    # Transformer baseline (CPU-friendly)
    run_distilbert_lite(ds, tables_dir)


if __name__ == "__main__":
    main()
