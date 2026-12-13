import argparse
import json
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]

DIRECTORY = ROOT / "outputs/final_test"
SELECTION = DIRECTORY / "selection.json"
BASELINES = {"random": "209oqocx", "pretrained": "aw20bflz"}
LLM_RUN = "0a8qe7jy"


def summary(run_id):
    path, = (ROOT / "wandb").glob(f"run-*-{run_id}/files/wandb-summary.json")
    return json.loads(path.read_text())


def select_models(baselines, llm_run):
    import optuna
    from optuna.trial import TrialState

    if SELECTION.exists():
        raise FileExistsError(f"Selection already frozen: {SELECTION}")
    selected = {}
    storage = f"sqlite:///{ROOT / 'studies/hpo.sqlite3'}"
    for name, run_id in baselines.items():
        candidates = [{"run_id": run_id,
                       "checkpoint": str(ROOT / "checkpoints" / f"{run_id}.pt"),
                       "validation_accuracy": summary(run_id)["best_val_accuracy"],
                       "source": "baseline", "params": {}}]
        try:
            study = optuna.load_study(study_name=f"{name}-full", storage=storage)
        except KeyError:
            print(f"WARNING: No {name} full-data study; using baseline", flush=True)
        else:
            trials = study.get_trials(states=(TrialState.COMPLETE,))
            if not trials:
                print(f"WARNING: No completed {name} full-data trial; using baseline", flush=True)
            for trial in trials:
                checkpoint = Path(trial.user_attrs["checkpoint"])
                candidates.append({"run_id": checkpoint.stem, "checkpoint": str(checkpoint),
                                   "validation_accuracy": trial.value,
                                   "source": "full", "trial": trial.number, "params": trial.params})
        # In a tie, keep the baseline. Never use a subset-trained checkpoint.
        selected[name] = max(candidates, key=lambda c: c["validation_accuracy"])
        if not Path(selected[name]["checkpoint"]).is_file():
            raise FileNotFoundError(selected[name]["checkpoint"])

    # The winner of the four completed prompt validation experiments.
    llm_summary = summary(llm_run)
    rows = [json.loads(line) for line in (ROOT / f"outputs/llm/{llm_run}.jsonl").read_text().splitlines()]
    if len(rows) != 1000 or [r["index"] for r in rows] != list(range(1000)):
        raise ValueError("Expected a complete reasoning validation run")
    accuracy = sum(r["label"] == r["prediction"] for r in rows) / len(rows)
    if abs(accuracy - llm_summary["val/accuracy"]) > 1e-9:
        raise ValueError("LLM validation predictions and W&B summary disagree")
    template = (ROOT / "prompts/reasoning.txt").read_text(encoding="utf-8")
    configs = list((ROOT / "wandb").glob(f"run-*-{llm_run}/files/config.yaml"))
    if configs:
        import yaml

        config = yaml.safe_load(configs[0].read_text())
        for key, expected in {"prompt": "reasoning.txt", "prompt_template": template,
                              "effort": "off", "split": "validation",
                              "served_model": "qwen4-35b-a3b-compact",
                              "temperature": 0, "max_tokens": 4096}.items():
            if config[key]["value"] != expected:
                raise ValueError(f"LLM validation configuration differs: {key}")
    else:
        print("WARNING: Local W&B config not found; using the previously selected reasoning prompt", flush=True)
    selected["llm"] = {"run_id": llm_run, "validation_accuracy": accuracy,
                       "prompt": "reasoning.txt", "effort": "off",
                       "prompt_template": template,
                       "served_model": "qwen4-35b-a3b-compact"}
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with SELECTION.open("x") as file:
        json.dump(selected, file, indent=2)
    print(f"Frozen selection: {SELECTION}\n{json.dumps(selected, indent=2)}", flush=True)


def evaluate_transformer(name, selected):
    import torch
    import wandb
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, DataCollatorWithPadding
    from src.data import MODEL_NAME, load_data
    from src.model import build_model
    from src.metrics import test_metrics

    path = DIRECTORY / f"{name}.jsonl"
    if path.with_suffix(".metrics.json").exists():
        raise FileExistsError(f"Test evaluation already completed: {path}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    data = load_data(tokenizer, "test")
    loader = DataLoader(data, batch_size=256, collate_fn=DataCollatorWithPadding(tokenizer))
    params = selected["params"]
    model = build_model(False, params.get("hidden_dropout", 0.1),
                        params.get("classifier_dropout", 0.1))
    model.load_state_dict(torch.load(selected["checkpoint"], map_location="cpu", weights_only=True))
    model.to("cuda").eval()
    labels, predictions = [], []
    loss = 0.0
    with wandb.init(project="nlp-2", name=f"test-{name}", config={
        **selected, "model": MODEL_NAME, "pretrained": name == "pretrained",
        "split": "test", "n_examples": len(data), "precision": "bf16", "batch_size": 256,
    }) as run:
        start = perf_counter()
        with torch.inference_mode():
            for batch in loader:
                batch = {key: value.to("cuda") for key, value in batch.items()}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    output = model(**batch)
                loss += output.loss.item() * len(batch["labels"])
                labels.extend((batch["labels"] + 1).tolist())
                predictions.extend((output.logits.argmax(dim=-1) + 1).tolist())
        with path.open("w") as file:
            for i, (label, pred) in enumerate(zip(labels, predictions)):
                file.write(json.dumps({"index": i, "label": label, "prediction": pred}) + "\n")
        test_metrics(run, path, labels, predictions, {"test/loss": loss / len(labels),
                                                       "inference_seconds": perf_counter() - start})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["select", "random", "pretrained"])
    parser.add_argument("--random-baseline", default=BASELINES["random"])
    parser.add_argument("--pretrained-baseline", default=BASELINES["pretrained"])
    parser.add_argument("--llm-run", default=LLM_RUN)
    args = parser.parse_args()
    if args.action == "select":
        select_models({"random": args.random_baseline, "pretrained": args.pretrained_baseline},
                      args.llm_run)
    else:
        evaluate_transformer(args.action, json.loads(SELECTION.read_text())[args.action])


if __name__ == "__main__":
    main()
