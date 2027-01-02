
import torch

from atlas.training.ag_news_trainer import AGNewsTrainer


def main():

    trainer = AGNewsTrainer(
        batch_size=8,
        learning_rate=2e-5,
        epochs=3,
    )

    # Verify DataLoader.
    batch = next(iter(trainer.train_loader))

    print("\n--- DataLoader Verification ---")

    for key, value in batch.items():
        print(
            f"{key}: shape={value.shape}, "
            f"dtype={value.dtype}"
        )

    print("\nBatch labels:", batch["labels"].tolist())

    assert batch["input_ids"].shape[0] == 8
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    assert batch["labels"].shape == (8,)
    assert batch["input_ids"].shape[1] <= 160

    print("\nDataLoader verification successful!")

    # Verify model.
    print("\n--- Model Verification ---")

    model_device = next(trainer.model.parameters()).device

    print("Model device:", model_device)

    total_parameters = sum(
        p.numel() for p in trainer.model.parameters()
    )

    print("Total parameters:", total_parameters)

    assert model_device.type == trainer.device.type
    assert total_parameters > 0

    # Verify optimizer.
    print("\n--- Optimizer Verification ---")

    print("Optimizer:", type(trainer.optimizer).__name__)
    print("Learning rate:", trainer.learning_rate)

    assert isinstance(trainer.optimizer, torch.optim.AdamW)

    print("\nAll AG News trainer initialization tests passed!")


if __name__ == "__main__":
    main()
