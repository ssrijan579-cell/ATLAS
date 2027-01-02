
from atlas.data.ag_news_dataset import load_ag_news_datasets


def main():
    datasets = load_ag_news_datasets()

    train = datasets["train"]
    validation = datasets["validation"]

    print("\n--- Dataset Verification ---")

    print("Training size:", len(train))
    print("Validation size:", len(validation))

    print("\nTraining columns:", train.column_names)

    sample = train[0]

    print("\nSample keys:", sample.keys())
    print("Input token count:", len(sample["input_ids"]))
    print("Attention mask length:", len(sample["attention_mask"]))
    print("Label:", sample["labels"])

    assert len(train) == 108000
    assert len(validation) == 12000

    assert "input_ids" in train.column_names
    assert "attention_mask" in train.column_names
    assert "labels" in train.column_names

    assert len(sample["input_ids"]) <= 160
    assert len(sample["input_ids"]) == len(sample["attention_mask"])

    print("\nAG News dataset pipeline verified!")


if __name__ == "__main__":
    main()
