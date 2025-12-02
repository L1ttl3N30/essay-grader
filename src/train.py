import argparse
import logging
import os
from datetime import datetime
from typing import Dict, Any, List

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from .rubric_loader import load_rubric_config, RubricConfig
from .utils import setup_logging, ensure_dir, save_json


logger = logging.getLogger(__name__)


class EssayDataset(Dataset):
    """
    Simple Dataset for essay texts with multiple regression targets.
    """

    def __init__(
        self,
        texts: List[str],
        labels: torch.Tensor,
        tokenizer: AutoTokenizer,
        max_length: int = 512,
    ) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        text = self.texts[idx]
        enc = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )
        item = {key: torch.tensor(val) for key, val in enc.items()}
        item["labels"] = self.labels[idx]
        return item


def build_labels_tensor(df: pd.DataFrame, rubric: RubricConfig) -> torch.Tensor:
    labels_list: List[List[float]] = []
    for _, row in df.iterrows():
        row_labels: List[float] = []
        for metric in rubric.metrics:
            if metric.id not in df.columns:
                raise ValueError(f"Missing column '{metric.id}' in training CSV")
            row_labels.append(float(row[metric.id]))
        labels_list.append(row_labels)
    return torch.tensor(labels_list, dtype=torch.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train essay scoring model")
    parser.add_argument(
        "--train_csv",
        type=str,
        required=True,
        help="Path to training CSV file.",
    )
    parser.add_argument(
        "--rubric_config",
        type=str,
        default="configs/rubric.yaml",
        help="Path to rubric YAML.",
    )
    parser.add_argument(
        "--base_model_name",
        type=str,
        default="roberta-base",
        help="HuggingFace base model name or local path.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/v1",
        help="Directory to save trained model.",
    )
    parser.add_argument(
        "--num_train_epochs",
        type=float,
        default=3.0,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=4,
        help="Batch size per device for training.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=4,
        help="Batch size per device for eval.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Learning rate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    logger.info("Loading rubric from %s", args.rubric_config)
    rubric = load_rubric_config(args.rubric_config)

    logger.info("Loading training CSV from %s", args.train_csv)
    df = pd.read_csv(args.train_csv)

    if "essay_text" not in df.columns:
        raise ValueError("Training CSV must contain 'essay_text' column")

    # Ensure all rubric metrics exist in CSV
    for metric in rubric.metrics:
        if metric.id not in df.columns:
            raise ValueError(
                f"Training CSV is missing column for metric '{metric.id}'. "
                f"Columns present: {list(df.columns)}"
            )

    texts = df["essay_text"].astype(str).tolist()
    labels_tensor = build_labels_tensor(df, rubric)

    train_texts, eval_texts, train_labels, eval_labels = train_test_split(
        texts, labels_tensor, test_size=0.1, random_state=args.seed
    )

    logger.info("Loading tokenizer and base model '%s'", args.base_model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model_name,
        num_labels=len(rubric.metrics),
        problem_type="regression",
    )

    train_dataset = EssayDataset(train_texts, train_labels, tokenizer)
    eval_dataset = EssayDataset(eval_texts, eval_labels, tokenizer)

    ensure_dir(args.output_dir)

    training_args = TrainingArguments(
        output_dir=os.path.join(args.output_dir, "train_outputs"),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        learning_rate=args.learning_rate,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_dir=os.path.join(args.output_dir, "logs"),
        logging_steps=50,
        seed=args.seed,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        preds = predictions.astype("float32")
        labels = labels.astype("float32")
        # Mean squared error over all metrics
        mse = ((preds - labels) ** 2).mean()
        return {"mse": float(mse)}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )

    logger.info("Starting training")
    trainer.train()
    logger.info("Training complete, saving model to %s", args.output_dir)

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # Save metadata.json
    metadata = {
        "base_model_name": args.base_model_name,
        "rubric_config": os.path.abspath(args.rubric_config),
        "trained_at": datetime.utcnow().isoformat() + "Z",
        "num_train_epochs": args.num_train_epochs,
        "metrics": [m.id for m in rubric.metrics],
        "scale": {"min": rubric.min_score, "max": rubric.max_score},
    }
    metadata_path = os.path.join(args.output_dir, "metadata.json")
    save_json(metadata, metadata_path)
    logger.info("Saved metadata to %s", metadata_path)


if __name__ == "__main__":
    main()
