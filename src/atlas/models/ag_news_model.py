
import torch
import torch.nn as nn
from transformers import AutoModel

from atlas.preprocessing.ag_news import MODEL_NAME


class AGNewsModel(nn.Module):
    """
    DistilBERT-based model for AG News classification.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        num_classes: int = 4,
        dropout_rate: float = 0.2,
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(model_name)

        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout_rate)

        self.classifier = nn.Linear(
            hidden_size,
            num_classes,
        )

        self.loss_function = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict:

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # Extract the contextual representation of [CLS].
        cls_representation = outputs.last_hidden_state[:, 0, :]

        # Apply dropout and classification head.
        cls_representation = self.dropout(cls_representation)

        logits = self.classifier(cls_representation)

        loss = None

        if labels is not None:
            loss = self.loss_function(logits, labels)

        return {
            "loss": loss,
            "logits": logits,
        }
