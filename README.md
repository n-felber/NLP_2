# NLP HS26 — Project 2: Abductive Commonsense Reasoning

Comparison of randomly initialized RoBERTa-base, pretrained RoBERTa-base and Qwen4-35B-A3B on the HSLU ART course split. The two Transformers share the same architecture and input representation; the LLM is evaluated through prompt engineering without task-specific weight updates.

**Author:** Noé Felber

**License:** [MIT](LICENSE) (project code; third-party datasets and model weights retain their respective licenses).

## Results

| Selected model | Validation accuracy | Test accuracy |
|---|---:|---:|
| Random RoBERTa (optimized) | 51.30% | 51.50% |
| Pretrained RoBERTa (baseline) | 87.70% | 64.16% |
| Qwen4 (reasoning prompt, thinking off) | 94.90% | 83.09% |

See [experimental results and error analysis](docs/results.md), [design decisions](docs/decisions.md) and the original [expectations](EXPECTATIONS.md). Selection used validation accuracy only; the test set was evaluated after freezing all choices. Invalid predictions count as incorrect.

## Model and input

RoBERTa-base uses 12 encoder layers, 768 hidden dimensions and 12 attention heads. Both initializations use the original byte-level BPE tokenizer and a joint sequence of `Observation 1`, `Observation 2`, `Hypothesis 1`, `Hypothesis 2` fields separated by `</s>`. Text is preserved without manual normalization or truncation; sequences beyond 512 tokens are rejected. Batches are dynamically padded with attention masks. The classification head uses the first-token representation, dropout, a dense layer with tanh, dropout, and two output logits. Training uses cross-entropy with labels remapped from 1/2 to 0/1. In both models all parameters are trainable; the pretrained variant starts from the pretrained encoder and a new classification head. The LLM receives textual fields and emits an answer parsed as 1 or 2.

## Setup

Experiments were run on HSLU GPUHub (Linux, NVIDIA A16, 15 GiB VRAM). Python 3.12 and `uv` are required. The training and Transformer evaluation code requires CUDA; the unit tests use CPU/synthetic inputs.

```bash
uv sync --locked
uv run wandb login
uv run python scripts/download_data.py
uv run python -m unittest discover -s tests -v
```

Use your authorized W&B endpoint/account. GPUHub used `https://api.forge.coreweave.com`; credentials are not committed. The course dataset is [`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26) (1,000 validation / 1,532 test). The download script saves the provided splits; training and prompt selection load only train/validation. The Transformer checkpoint/tokenizer are [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base).

## Reproduce the experiments

Run sequentially from the repository root on a free GPU.

### Transformer training

```bash
uv run python -m src.train
uv run python -m src.train --pretrained
uv run python -m src.hpo --trials 15
uv run python -m src.hpo --pretrained --trials 10
uv run python -m src.hpo --full --top-k 1
uv run python -m src.hpo --pretrained --full --top-k 1
```

The HPO database is `studies/hpo.sqlite3`; `--trials` adds trials to an existing subset study. The original studies were run in multiple batches and one pretrained attempt failed and was repeated. A single fresh invocation may yield different TPE suggestions. Fixed seed 42 reduces but does not eliminate numerical nondeterminism. `--full` retrains the best distinct subset configurations from fresh weights (random or pretrained as appropriate), not from subset checkpoints. Best checkpoints are in `checkpoints/`.

### LLM validation

```bash
bash scripts/setup_strata.sh
for prompt in zero_shot zero_shot_detailed few_shot reasoning; do
    uv run python -m src.llm --prompt "prompts/$prompt.txt" --effort off
done
bash scripts/stop_strata.sh
```

The setup script pins Strata 0.2.30, uses the Qwen4 engine 0.1.79 provided by that release, verifies the Compact v3 model SHA-256 and serves on localhost:8080 (8,192 context, one request at a time). No external inference service is used. The quick-tuning plan did not offer additional reproducible settings on this GPU. The evaluator uses temperature 0 and a 4,096 generation-token limit. Five fixed training examples (seed 42) are used for few-shot prompting. `few_shot_reasoning.txt` and `--effort xhigh` were prepared but not evaluated in the final experiment budget.

### Final evaluation

Compare the completed full-data Transformer checkpoints with their respective baselines, and inspect the four LLM validation runs. For the submitted experiments, `reasoning.txt` with thinking off was the LLM winner. The following reproduces the final selection procedure using that same prompt; replace the placeholder run IDs with the IDs of your completed reproduction runs before executing:

```bash
uv run python -m src.final_eval select \
    --random-baseline RANDOM_BASELINE_ID \
    --pretrained-baseline PRETRAINED_BASELINE_ID \
    --llm-run REASONING_VALIDATION_ID
uv run python -m src.final_eval random
uv run python -m src.final_eval pretrained
bash scripts/setup_strata.sh
uv run python -m src.llm --prompt prompts/reasoning.txt --effort off --split test
bash scripts/stop_strata.sh
```

The selector compares full-data Transformer candidates automatically; the reasoning validation run is explicitly supplied. The selector and test commands enforce the frozen selection and prevent overwriting completed test metrics. The original final runs used IDs `f2ev6s8c`, `aw20bflz` and `0a8qe7jy` for selection; test run IDs are in [results](docs/results.md).

## Repository layout

- `src/data.py`, `src/model.py`: joint input tokenization, dynamic padding and two-logit Transformer.
- `src/train.py`, `src/hpo.py`: training, early stopping, checkpointing and two-stage HPO.
- `prompts/`, `src/llm.py`: prompt templates, local inference and answer parsing.
- `src/final_eval.py`, `src/metrics.py`: frozen model selection, test evaluation and confusion matrices.
- `scripts/`: data download, memory benchmark, Strata setup/shutdown and overnight execution.
- `tests/`: small CPU unit tests with synthetic data and mocked external interfaces.
- `docs/`: decisions, results and qualitative error analysis.

Generated files (`data/`, `checkpoints/`, `studies/`, `outputs/`, `wandb/`) are excluded from Git. Preserve them separately for the submitted run, particularly the selected weights, Optuna database and `outputs/final_test/selection.json`, `*.jsonl`, `*.metrics.json`. W&B retains the logged experiment metrics and confusion matrices. 

## Acknowledgments

- Course dataset: HSLU ART split (`amarfurt/art-nlp-hs26`); original ART task: Bhagavatula et al., [Abductive Commonsense Reasoning](https://arxiv.org/abs/1908.05739).
- Transformer checkpoint and implementation: [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base), Hugging Face Transformers and PyTorch; dataset loading: Hugging Face Datasets.
- LLM inference: [Strata](https://github.com/Niko1221/Strata) (pinned release in `scripts/setup_strata.sh`), Qwen4-35B-A3B Compact v3 weights distributed through Strata. HPO: Optuna; experiment tracking: Weights & Biases.
- OpenAI ChatGPT assisted with the preprocessing, model/training/HPO implementation, prompt templates, Strata scripts, evaluation and parser fixes, tests, and drafting the documentation and interpretation. I made the project decisions and executed the experiments; I am responsible for reviewing and understanding the submitted code and conclusions.
