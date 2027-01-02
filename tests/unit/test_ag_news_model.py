
import torch

from atlas.models.ag_news_model import AGNewsModel
from atlas.preprocessing.ag_news import AGNewsPreprocessor
from atlas.preprocessing.collators import AGNewsCollator


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("Selected device:", device)

    # Prepare sample data.
    texts = [
        "Apple announced a new technology today.",
        "The football team won the championship.",
        "Stock markets recorded strong growth.",
        "Scientists discovered a new planet.",
        "The government announced international trade reforms.",
    ]

    labels = [3, 1, 2, 3, 2]

    preprocessor = AGNewsPreprocessor()
    collator = AGNewsCollator(preprocessor.tokenizer)

    encoded = preprocessor.encode(texts, labels)

    features = [
        {
            "input_ids": encoded["input_ids"][i],
            "attention_mask": encoded["attention_mask"][i],
            "labels": encoded["labels"][i],
        }
        for i in range(len(texts))
    ]

    batch = collator(features)

    # Move batch to device.
    batch = {
        key: value.to(device)
        for key, value in batch.items()
    }

    # Initialize model.
    model = AGNewsModel()
    model = model.to(device)

    model.train()

    # Forward pass.
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
    )


    # Verify gradient flow.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-5,
    )

    optimizer.zero_grad()

    outputs["loss"].backward()

    # Classification head gradients.
    classifier_grad = model.classifier.weight.grad

    # Encoder gradients.
    encoder_grad = next(
        parameter.grad
        for parameter in model.encoder.parameters()
        if parameter.grad is not None
    )

    assert classifier_grad is not None
    assert encoder_grad is not None

    assert torch.isfinite(classifier_grad).all()
    assert torch.isfinite(encoder_grad).all()

    print("\n--- Gradient Verification ---")
    print(
        "Classifier gradient norm:",
        classifier_grad.norm().item()
    )
    print(
        "Encoder gradient norm:",
        encoder_grad.norm().item()
    )

    # Perform one optimizer update.
    optimizer.step()

    if device.type == "mps":
        torch.mps.synchronize()

    print("Optimizer update successful!")


    torch.mps.synchronize() if device.type == "mps" else None

    print("\n--- AG News Model Results ---")
    print("Device:", device)
    print("Input shape:", batch["input_ids"].shape)
    print("Logits shape:", outputs["logits"].shape)
    print("Loss:", outputs["loss"].item())

    predictions = outputs["logits"].argmax(dim=1)

    print("Predictions:", predictions.tolist())
    print("Actual labels:", labels)

    assert outputs["logits"].shape == (5, 4)
    assert outputs["loss"].ndim == 0
    assert torch.isfinite(outputs["loss"]).item()

    print("\nAG News model forward pass successful!")


if __name__ == "__main__":
    main()
