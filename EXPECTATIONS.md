# Project 2 — Expectations

These are my predictions for the best validation and test accuracy of each model in the ART abductive commonsense reasoning task. They are **expectations, not experimental results**, and I will compare them with the measured results after evaluation.

| Model | Expected validation accuracy | Expected test accuracy |
|---|---:|---:|
| Randomly initialized Transformer (trained on ART) | **75%** | **60%** |
| Pretrained Transformer (fine-tuned on ART) | **90%** | **80%** |
| LLM (8B+ parameters, prompt engineered) | **98%** | **95%** |

## Rationale

### Randomly initialized Transformer

I expect **75% validation accuracy** and **60% test accuracy**. Self-attention should help the model capture relationships between observations and hypotheses, but learning useful language representations from the relatively small ART training split will be difficult. I therefore expect a substantial generalization gap.

### Pretrained Transformer

I expect **90% validation accuracy** and **80% test accuracy**. Pretraining should give the model stronger linguistic and commonsense representations than a randomly initialized Transformer. Fine-tuning on ART should allow it to adapt these representations to the task, although I still expect some overfitting or distribution mismatch.

### LLM (8B+ parameters)

I expect **98% validation accuracy** and **95% test accuracy**. I anticipate that a large, instruction-following language model can use its broad prior knowledge and a carefully designed prompt to distinguish plausible from implausible hypotheses with high accuracy, even without task-specific fine-tuning. This is my most optimistic prediction and may prove too high.

## Reference point: Project 1

My Project 1 models achieved the following accuracies:

| Model | Validation accuracy | Test accuracy |
|---|---:|---:|
| Embeddings + classifier | 66.20% | 51.04% |
| Embeddings + GRU + classifier | 70.90% | 53.85% |

The large validation-to-test gaps in Project 1 make me cautious about generalization. I expect Project 2's pretrained models to improve test performance, but I will evaluate whether the predicted improvements and smaller gaps actually occur.
