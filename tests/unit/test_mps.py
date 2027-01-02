
import torch


def main():
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS GPU is unavailable")

    device = torch.device("mps")

    # Create tensors directly on Apple's GPU
    x = torch.randn(1000, 1000, device=device)
    y = torch.randn(1000, 1000, device=device)

    # Matrix multiplication
    result = torch.matmul(x, y)

    # Synchronize GPU execution before checking results
    torch.mps.synchronize()

    print("GPU operation successful!")
    print("Device:", result.device)
    print("Output shape:", result.shape)
    print("All values finite:", torch.isfinite(result).all().item())


if __name__ == "__main__":
    main()
