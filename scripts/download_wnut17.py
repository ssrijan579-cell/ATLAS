
from datasets import load_dataset

def main():
    print("Downloading WNUT 17 dataset...")

    dataset = load_dataset("flaitenberger/wnut_17")

    output_path = "data/raw/wnut_17"
    dataset.save_to_disk(output_path)

    print("\nWNUT 17 downloaded successfully!")
    print(dataset)

    for split, data in dataset.items():
        print(f"{split}: {len(data)} records")

    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
