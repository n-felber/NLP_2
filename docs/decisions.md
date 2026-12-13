## Transformer Architecture

- **Available options:** DistilBERT, BERT-base, RoBERTa-base.
- **My choice:** RoBERTa-base.
- **Reasoning / implications:** I chose RoBERTa-base because I expect its more extensive pretraining to provide better performance on the ART commonsense reasoning task. I accept the higher computational cost compared to DistilBERT. I will use the same architecture and tokenizer for both the randomly initialized and pretrained models to investigate the effect of pretraining.

## Input Representation

- **Available options:** Joint classification or multiple-choice classification with independently encoded candidate stories.
- **My choice:** Joint classification.
- **Reasoning / implications:** I expect direct interaction between both hypotheses through self-attention to improve the model's ability to identify contradictions and compare their plausibility. I will encode all four input fields in a single sequence and predict which hypothesis is more plausible.

## Input Formatting

- **Available options:** Special separator tokens, descriptive text labels, or both.
- **My choice:** Both descriptive labels and RoBERTa's separator tokens.
- **Reasoning / implications:** I want to make field boundaries explicit while providing semantic information about the role of each field. I will use the same input format for both Transformer models to ensure a fair comparison.

## Preprocessing

- **Available options:** Manual text preprocessing or using RoBERTa's original tokenizer without additional text normalization.
- **My choice:** Use RoBERTa's original tokenizer and vocabulary. Preserve casing, punctuation, stopwords and original word forms. No truncation. Use dynamic padding and attention masks. Convert labels from 1/2 to 0/1.
- **Reasoning / implications:** I want to preserve all available information and remain consistent with RoBERTa's pretraining. Dynamic padding avoids unnecessary computation. Sequences exceeding the model's maximum length must be handled explicitly rather than silently truncated.