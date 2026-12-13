from pathlib import Path

from datasets import load_from_disk
from transformers import AutoTokenizer, DataCollatorWithPadding

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "FacebookAI/roberta-base"


def load_data(tokenizer):
    dataset = load_from_disk(str(ROOT / "data/art"))

    assert set(dataset["train"].unique("label")) == {1, 2}

    def preprocess(row):
        text = (
            f"Observation 1: {row['observation_1']} </s> "
            f"Observation 2: {row['observation_2']} </s> "
            f"Hypothesis 1: {row['hypothesis_1']} </s> "
            f"Hypothesis 2: {row['hypothesis_2']}"
        )

        encoded = tokenizer(text, truncation=False)

        if len(encoded["input_ids"]) > 512:
            raise ValueError("Sequence exceeds 512 tokens")

        encoded["labels"] = row["label"] - 1
        return encoded

    return dataset.map(
        preprocess,
        remove_columns=dataset["train"].column_names,
    )


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataset = load_data(tokenizer)
    collator = DataCollatorWithPadding(tokenizer)

    train = dataset["train"]

    print(tokenizer.decode(train[0]["input_ids"]))
    print("Maximum training length:",
          max(len(row) for row in train["input_ids"]))

    batch = collator([train[0], train[1]])
    print(batch)