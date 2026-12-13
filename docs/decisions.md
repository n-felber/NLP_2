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

## Training Framework

- **Available options:** Native PyTorch or Hugging Face Trainer.
- **My choice:** Native PyTorch.
- **Reasoning / implications:** I want full control over the training process and reuse the training logic from Project 1. This allows me to calculate training accuracy directly during training without additional forward passes, avoid additional dependencies, and maintain a transparent implementation.

## Optimizer

- **Available options:** SGD, Adam, AdamW, Adafactor.
- **My choice:** AdamW for both Transformer models.
- **Reasoning / implications:** AdamW is a well-established optimizer for Transformer training. It combines adaptive learning rates with decoupled weight decay and is consistent with my Project 1 implementation.

## Learning Rate and Scheduler

- **Available options:** Constant learning rate, linear warmup with linear decay, or linear warmup with cosine decay.
- **My choice:** Linear warmup for the first 10% of training steps, followed by linear decay. Initial peak learning rates of `1e-4` for the randomly initialized model and `2e-5` for the pretrained model.
- **Reasoning / implications:** Warmup can stabilize early Transformer training, while subsequent decay allows smaller parameter updates towards the end of training. I use different initial learning rates because learning representations from scratch and adapting pretrained representations have different optimization requirements. I will optimize the learning rate based on validation performance.

## Regularization and Gradient Clipping

- **Available options:** Dropout, weight decay, label smoothing, normalization and gradient clipping.
- **My choice:** Keep RoBERTa's default dropout (0.1) and LayerNorm. Use weight decay of 0.01, no label smoothing, and gradient clipping with a maximum gradient norm of 1.0.
- **Reasoning / implications:** I want to establish a baseline using the model's standard regularization settings before optimizing them. Gradient clipping limits excessively large gradients and helps stabilize training.