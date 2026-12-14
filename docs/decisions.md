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

## Training Precision

- **Available options:** FP32, FP16 mixed precision, BF16 mixed precision.
- **My choice:** BF16 mixed precision with FP32 model parameters.
- **Reasoning / implications:** My NVIDIA A16 supports BF16. I want to reduce activation memory consumption and improve training efficiency while maintaining numerical stability without requiring gradient scaling.

## Batch Size

- **Available options:** 32, 64, 128, 256.
- **My choice:** Fixed batch size of 256 for both Transformer models, without gradient accumulation or batch size optimization.
- **Reasoning / implications:** I benchmarked all four batch sizes using the longest training sequences, BF16 mixed precision and AdamW. Batch size 256 was the largest tested size that fit into GPU memory, with a peak allocation of 13.31 GiB out of approximately 15 GiB. Following the professor's recommendation, I keep the batch size fixed during hyperparameter optimization.

## Training Duration and Model Selection

- **Available options:** Fixed training duration or early stopping based on validation loss or accuracy.
- **My choice:** Maximum 30 epochs, early stopping with patience 7 based on validation accuracy, and checkpointing only the model with the highest validation accuracy. Evaluate once per epoch and use a fixed random seed of 42.
- **Reasoning / implications:** I want to give both models sufficient time to learn while avoiding unnecessary training and overfitting. I select checkpoints based on validation accuracy because accuracy is my primary evaluation metric.

## Hyperparameter Optimization

- **Available options:** Manual search, grid search, random search, Bayesian optimization, and multi-fidelity optimization.
- **My choice:** Two-stage optimization using Optuna's multivariate TPE sampler, three startup trials, and persistent SQLite storage. I use a fixed, stratified 30% subset of the training data with seed 42 for initial optimization. I subsequently retrain the three best distinct configurations per architecture on the full training dataset.
- **Search space:** Learning rate {1e-6, 1e-5, 1e-4, 1e-3}, weight decay {0, 0.001, 0.01, 0.1}, hidden dropout 0–0.3, classifier dropout 0–0.5, warmup ratio {0, 0.05, 0.1, 0.2}.
- **Reasoning / implications:** I want to explore more hyperparameter configurations within my computational budget. Since optimal hyperparameters may depend on training dataset size and the number of optimizer updates, I verify the most promising configurations through full-data training. I use identical search spaces but separate studies for both architectures. Model selection is based exclusively on validation accuracy.

## LLM Selection and Inference

- **My choice:** Qwen4-35B-A3B using Strata's Compact quantization on HSLU GPUHub, with quick hardware tuning.
- **Reasoning / implications:** I chose a recent mixture-of-experts model with 35 billion main model parameters and approximately 3 billion active parameters per token. Strata provides hardware-specific inference optimization, while Compact reduces memory requirements.

## LLM Experiment Design

- **My choice:** Optimize prompt design and thinking effort while keeping temperature fixed at 0. Store prompts in individual text files and track experiments in W&B.
- **Reasoning / implications:** I want to investigate the impact of prompt engineering and inference-time reasoning on model performance. Keeping temperature fixed reduces variability and improves reproducibility. Separate prompt files make experiments easier to reproduce and compare.

## Final Experiment Budget and Selection

- **Available options:** Complete all planned top-three retraining and additional LLM prompt/thinking trials, or reduce the remaining experiment budget.
- **My choice:** After 15 completed random and 10 completed pretrained subset trials, retrain only the best distinct configuration for each Transformer on the full training set. Compare each with its full-data baseline by best validation accuracy. Use the reasoning prompt with thinking disabled for the LLM final test (94.9% validation accuracy);
- **Reasoning / implications:** I prioritize finishing all three held-out test evaluations before the submission deadline. I freeze the choices before loading the test split and count invalid LLM answers as incorrect. I retain predictions and confusion matrices for error analysis. If a full-data retraining attempt fails, I use the best completed full-data candidate rather than a subset checkpoint.

## LLM Runtime and Answer Parsing

- **My choice:** Use Strata 0.2.30 with engine 0.1.79 and the verified Compact v3 weights, context 8192, generation limit 4096, temperature 0 and one request at a time. Retain the default hardware settings after inspecting the quick-tuning plan. Accept explicit first- or last-line answers, rejecting conflicting explicit answers and counting invalid responses as incorrect without retries.
- **Reasoning / implications:** The tuning plan offered no additional quick optimizations without potentially changing answers or repeatability. The parser was corrected after the aborted zero-shot runs and kept fixed for all four completed prompt comparisons.

## Final Error Analysis

- **Available options:** Inspect arbitrary errors or sample by model correctness.
- **My choice:** Select three examples per outcome group with seed 42; compare the three models' predictions, the reference label and the LLM explanation.
- **Reasoning / implications:** I examine complementary strengths and errors without cherry-picking examples. The analysis is illustrative; I do not relabel the data or tune on test errors.
