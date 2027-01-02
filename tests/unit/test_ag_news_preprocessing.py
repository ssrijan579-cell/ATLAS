
from atlas.preprocessing.ag_news import AGNewsPreprocessor


def test_ag_news_preprocessing():
    preprocessor = AGNewsPreprocessor()

    texts = [
        "Apple announced a new technology today.",
        "The football team won the championship.",
    ]

    labels = [3, 1]

    result = preprocessor.encode(texts, labels)

    assert len(result["input_ids"]) == 2
    assert len(result["attention_mask"]) == 2
    assert result["labels"] == [3, 1]

    for input_ids, attention_mask in zip(
        result["input_ids"],
        result["attention_mask"],
    ):
        assert len(input_ids) == len(attention_mask)
        assert len(input_ids) <= 160
        assert all(mask == 1 for mask in attention_mask)


def test_ag_news_without_labels():
    preprocessor = AGNewsPreprocessor()

    result = preprocessor.encode([
        "A new scientific discovery was announced."
    ])

    assert "labels" not in result
    assert len(result["input_ids"]) == 1


if __name__ == "__main__":
    test_ag_news_preprocessing()
    test_ag_news_without_labels()
    print("All AG News preprocessing tests passed!")
