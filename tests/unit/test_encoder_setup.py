
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "distilbert/distilbert-base-cased"


def main():
    # 1. Select Apple GPU
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("Selected device:", device)

    # 2. Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True
    )

    # 3. Load pretrained Transformer encoder
    print("\nLoading pretrained DistilBERT encoder...")

    model = AutoModel.from_pretrained(MODEL_NAME)

    # 4. Move model to GPU
    model = model.to(device)

    # 5. Set evaluation mode
    model.eval()

    # 6. Prepare sample input
    text = "Apple announced a new technology today."

    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    # Move input tensors to the same device as model
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # 7. Run forward pass without calculating gradients
    with torch.inference_mode():
        outputs = model(**inputs)

    torch.mps.synchronize() if device.type == "mps" else None

    # 8. Inspect Transformer representations
    hidden_states = outputs.last_hidden_state

    print("\n--- Encoder Results ---")
    print("Model:", MODEL_NAME)
    print("Device:", hidden_states.device)
    print("Hidden state shape:", hidden_states.shape)
    print("Hidden dimension:", model.config.hidden_size)
    print("Transformer layers:", model.config.n_layers)
    print("Total parameters:", sum(
        parameter.numel() for parameter in model.parameters()
    ))
    print("All outputs finite:", torch.isfinite(hidden_states).all().item())


if __name__ == "__main__":
    main()
