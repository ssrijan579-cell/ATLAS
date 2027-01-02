
import math

from atlas.training.ag_news_trainer import AGNewsTrainer


def main():

    trainer = AGNewsTrainer(
        batch_size=8,
        learning_rate=2e-5,
        epochs=3,
    )

    print("\n--- Training Smoke Test ---")

    train_loss = trainer.train_one_epoch(max_batches=2)

    print("Training loss:", train_loss)

    assert math.isfinite(train_loss)
    assert train_loss > 0

    print("\n--- Validation Smoke Test ---")

    metrics = trainer.validate_one_epoch(max_batches=2)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
        assert math.isfinite(value)

    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["f1"] <= 1

    print("\nAG News training and validation smoke tests passed!")


if __name__ == "__main__":
    main()
