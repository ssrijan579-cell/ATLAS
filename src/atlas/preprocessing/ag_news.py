
from typing import Any

from transformers import AutoTokenizer


MODEL_NAME = "distilbert/distilbert-base-cased"
MAX_LENGTH = 160

CLASS_NAMES = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}


class AGNewsPreprocessor:
    """
    Prepares AG News articles for DistilBERT classification.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        max_length: int = MAX_LENGTH,
    ) -> None:

        if max_length <= 0:
            raise ValueError("max_length must be positive.")

        self.model_name = model_name
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
        )

    def encode(
        self,
        texts: list[str],
        labels: list[int] | None = None,
    ) -> dict[str, Any]:

        if not texts:
            raise ValueError("texts cannot be empty.")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every text must be a non-empty string.")

        if labels is not None:
            if len(labels) != len(texts):
                raise ValueError("Number of labels must match number of texts.")

            if any(label not in CLASS_NAMES for label in labels):
                raise ValueError("Labels must be integers from 0 to 3.")

        encoded = self.tokenizer(
            texts,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_attention_mask=True,
        )

        result = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }

        if labels is not None:
            result["labels"] = labels

        return result
