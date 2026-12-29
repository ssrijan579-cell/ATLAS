
from datasets import load_dataset


def main():
    print("Downloading STS-B dataset...")

    dataset = load_dataset(
        "nyu-mll/glue",
        data_dir="stsb"
    )

    output_path = "data/raw/stsb"
    dataset.save_to_disk(output_path)

    print("\nSTS-B downloaded successfully!")
    print(dataset)

    for split, data in dataset.items():
        print(f"{split}: {len(data)} records")

    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
