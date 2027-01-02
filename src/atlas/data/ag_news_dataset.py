
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split

from atlas.preprocessing.ag_news import (
    AGNewsPreprocessor,
)


PROJECT_ROOT = Path.home() / "Downloads" / "ATLAS"

TRAIN_PATH = (
    PROJECT_ROOT / "data" / "raw" / "ag_news" / "train.csv"
)


def load_ag_news_datasets(
    validation_size: float = 0.10,
    random_state: int = 42,
    max_length: int = 160,
) -> DatasetDict:
    """
    Load AG News, create a stratified validation split,
    and tokenize both datasets.
    """

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"AG News training file not found: {TRAIN_PATH}"
        )

    if not 0 < validation_size < 1:
        raise ValueError(
            "validation_size must be between 0 and 1."
        )

    print("Loading AG News training CSV...")

    dataframe = pd.read_csv(TRAIN_PATH)

    if dataframe[["text", "label"]].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    print("Original dataset size:", len(dataframe))

    # Create stratified training and validation splits.
    train_df, validation_df = train_test_split(
        dataframe,
        test_size=validation_size,
        random_state=random_state,
        stratify=dataframe["label"],
    )

    train_df = train_df.reset_index(drop=True)
    validation_df = validation_df.reset_index(drop=True)

    print("Training records:", len(train_df))
    print("Validation records:", len(validation_df))

    # Convert pandas DataFrames into Hugging Face datasets.
    train_dataset = Dataset.from_pandas(
        train_df,
        preserve_index=False,
    )

    validation_dataset = Dataset.from_pandas(
        validation_df,
        preserve_index=False,
    )

    datasets = DatasetDict({
        "train": train_dataset,
        "validation": validation_dataset,
    })

    # Initialize tokenizer.
    preprocessor = AGNewsPreprocessor(
        max_length=max_length
    )

    def tokenize_batch(batch):
        return preprocessor.tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
            return_attention_mask=True,
        )

    print("\nTokenizing training dataset...")

    datasets = datasets.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing AG News",
    )

    # Rename label to the field expected by the model.
    datasets = datasets.rename_column(
        "label",
        "labels",
    )

    # Remove token_type_ids because DistilBERT does not use them.
    for split in datasets:
      if "token_type_ids" in datasets[split].column_names:
        datasets[split] = datasets[split].remove_columns(
            ["token_type_ids"]
        )

    print("\nDataset preparation complete!")

    return datasets
