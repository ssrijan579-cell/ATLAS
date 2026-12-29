
from datasets import load_dataset
from pathlib import Path

def main():
    output_dir = Path("data/raw/ag_news")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading AG News dataset...")

    dataset = load_dataset("fancyzhx/ag_news")

    print("\nDataset downloaded successfully!")
    print(dataset)

    for split in dataset:
        output_path = output_dir / f"{split}.csv"
        dataset[split].to_csv(str(output_path))
        print(f"Saved: {output_path}")

    print("\nDownload complete!")

if __name__ == "__main__":
    main()
