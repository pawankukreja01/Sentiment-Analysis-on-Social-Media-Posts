import numpy as np
from datasets import DatasetDict
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer


def _tokenize(ds: DatasetDict, model_name: str, max_length: int = 96):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    def tok(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length
        )

    tokenized = ds.map(tok, batched=True)
    tokenized = tokenized.remove_columns(["text"])
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format("torch")
    return tokenized, tokenizer


def train_bertweet_lite(
    ds: DatasetDict,
    output_dir: str,
    epochs: int = 1,
    batch_size: int = 2,
    max_length: int = 96,
):
    model_name = "vinai/bertweet-base"
    tokenized, tokenizer = _tokenize(ds, model_name, max_length=max_length)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        logging_steps=100,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
    )

    trainer.train()
    return trainer, tokenizer, model_name
