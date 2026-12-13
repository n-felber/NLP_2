import torch
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from src.data import MODEL_NAME, load_data


def build_model(pretrained, hidden_dropout=0.1, classifier_dropout=0.1):
    config = AutoConfig.from_pretrained(
        MODEL_NAME, num_labels=2, hidden_dropout_prob=hidden_dropout,
        classifier_dropout=classifier_dropout,
    )
    if pretrained:
        return AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, config=config
        )
    return AutoModelForSequenceClassification.from_config(config)


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train = load_data(tokenizer, "train")
    batch = DataCollatorWithPadding(tokenizer)([train[0], train[1]])

    for pretrained in (False, True):
        model = build_model(pretrained)
        model.eval()
        with torch.no_grad():
            output = model(**batch)
        assert output.logits.shape == (2, 2)
        assert torch.isfinite(output.loss)
        print(f"Pretrained: {pretrained}, logits: {output.logits.shape}, loss: {output.loss.item():.4f}")
        del model
