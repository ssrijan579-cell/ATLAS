
import torch
from torch.utils.data import DataLoader

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from atlas.models.ag_news_model import AGNewsModel
from atlas.data.ag_news_dataset import load_ag_news_datasets
from atlas.preprocessing.ag_news import AGNewsPreprocessor
from atlas.preprocessing.collators import AGNewsCollator


class AGNewsTrainer:
    """
    Training engine for the AG News classification model.
    """

    def __init__(
        self,
        batch_size: int = 8,
        learning_rate: float = 2e-5,
        epochs: int = 3,
    ):

        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs

        # Select computation device.
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available() else "cpu"
        )

        print("Selected device:", self.device)

        # Load tokenizer.
        self.preprocessor = AGNewsPreprocessor()
        self.tokenizer = self.preprocessor.tokenizer

        # Initialize dynamic padding collator.
        self.collator = AGNewsCollator(self.tokenizer)

        # Load training and validation datasets.
        self.datasets = load_ag_news_datasets()

        # Create PyTorch DataLoaders.
        self.train_loader = DataLoader(
            self.datasets["train"],
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self.collator,
            num_workers=0,
            pin_memory=False,
        )

        self.validation_loader = DataLoader(
            self.datasets["validation"],
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.collator,
            num_workers=0,
            pin_memory=False,
        )

        print("\nDataLoaders initialized successfully!")
        print("Training batches:", len(self.train_loader))
        print("Validation batches:", len(self.validation_loader))

        # Initialize classification model.
        self.model = AGNewsModel()
        self.model = self.model.to(self.device)

        # Initialize optimizer.
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=0.01,
        )

        # Gradient clipping threshold.
        self.max_grad_norm = 1.0

        print("\nModel and optimizer initialized successfully!")

        print(
            "Total parameters:",
            sum(p.numel() for p in self.model.parameters())
        )

        print("Optimizer: AdamW")
        print("Learning rate:", self.learning_rate)
        print("Weight decay: 0.01")

    def train_one_epoch(self, max_batches=None):
        """
        Train the model for one epoch.

        Args:
            max_batches: Optional limit for smoke testing.
                         None means process the entire training dataset.

        Returns:
            Average training loss.
        """

        self.model.train()

        total_loss = 0.0
        processed_batches = 0

        for batch_index, batch in enumerate(self.train_loader):

            # Stop early when a batch limit is specified.
            if max_batches is not None and batch_index >= max_batches:
                break

            # Move batch to selected device.
            batch = {
                key: value.to(self.device)
                for key, value in batch.items()
            }

            # Clear previous gradients.
            self.optimizer.zero_grad(set_to_none=True)

            # Forward pass.
            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )

            loss = outputs["loss"]

            # Backpropagation.
            loss.backward()

            # Clip gradients.
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.max_grad_norm,
            )

            # Update model parameters.
            self.optimizer.step()

            total_loss += loss.item()
            processed_batches += 1

        if processed_batches == 0:
            raise ValueError("No training batches were processed.")

        average_loss = total_loss / processed_batches

        return average_loss

    def validate_one_epoch(self, max_batches=None):
        """
        Evaluate the model on the validation dataset.

        Args:
            max_batches: Optional limit for smoke testing.
                         None means process the entire validation dataset.

        Returns:
            Dictionary containing validation loss and classification metrics.
        """

        self.model.eval()

        total_loss = 0.0
        processed_batches = 0

        all_predictions = []
        all_labels = []

        with torch.inference_mode():

            for batch_index, batch in enumerate(self.validation_loader):

                # Stop early when a batch limit is specified.
                if max_batches is not None and batch_index >= max_batches:
                    break

                # Move batch to selected device.
                batch = {
                    key: value.to(self.device)
                    for key, value in batch.items()
                }

                # Forward pass without gradient calculation.
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )

                loss = outputs["loss"]

                total_loss += loss.item()
                processed_batches += 1

                # Get predicted classes.
                predictions = outputs["logits"].argmax(dim=1)

                # Collect predictions and actual labels.
                all_predictions.extend(
                    predictions.cpu().tolist()
                )

                all_labels.extend(
                    batch["labels"].cpu().tolist()
                )

        if processed_batches == 0:
            raise ValueError("No validation batches were processed.")

        # Calculate average validation loss.
        average_loss = total_loss / processed_batches

        # Calculate classification metrics.
        accuracy = accuracy_score(
            all_labels,
            all_predictions,
        )

        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0,
        )

        return {
            "loss": average_loss,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
