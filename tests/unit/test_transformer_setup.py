
from transformers import AutoTokenizer

MODEL_NAME = "distilbert/distilbert-base-cased"


def main():
    print("Loading DistilBERT tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True
    )

    sample_text = "Apple announced a new technology today."

    encoded = tokenizer(
        sample_text,
        return_tensors="pt"
    )

    print("\nTokenizer:", tokenizer.name_or_path)
    print("Fast tokenizer:", tokenizer.is_fast)
    print("Vocabulary size:", tokenizer.vocab_size)
    print("Tokens:", tokenizer.tokenize(sample_text))
    print("Input IDs:", encoded["input_ids"])
    print("Attention mask:", encoded["attention_mask"])


if __name__ == "__main__":
    main()
