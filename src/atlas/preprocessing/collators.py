import torch
from transformers import DataCollatorWithPadding

from transformers import DataCollatorWithPadding


class AGNewsCollator:
    """
    Dynamically pads AG News examples and converts them to PyTorch tensors.
    """

    def __init__(self, tokenizer):
        self.collator = DataCollatorWithPadding(
            tokenizer=tokenizer,
            padding=True,
            return_tensors="pt",
        )

    def __call__(self, features):
        return self.collator(features)