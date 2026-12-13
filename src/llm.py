import argparse
import json
import os
import re
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

import wandb
from datasets import load_from_disk
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen4-35B-A3B"
BASE_URL = os.environ.get("STRATA_URL", "http://127.0.0.1:8080").rstrip("/")
MAX_TOKENS = 4096


def parse_answer(text):
    # Accept explicit answers before or after an explanation.
    lines = [line.strip().replace("**", "").replace("`", "")
             for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    answers = set()
    for line in (lines[0], lines[-1]):
        match = re.fullmatch(
            r"(?:final\s+)?(?:(?:the\s+)?answer\s*(?:is\s+|[:=]\s*)?)?"
            r"(?:hypothesis\s*|h\s*)?[\"']?([12])[\"']?"
            r"(?:\s+is\s+(?:more plausible|the (?:more plausible hypothesis|clear choice)))?[.!]?",
            line, re.IGNORECASE,
        )
        if match:
            answers.add(int(match.group(1)))
    return answers.pop() if len(answers) == 1 else None


def request(path, payload=None):
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("STRATA_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(payload).encode() if payload is not None else None
    with urlopen(Request(BASE_URL + path, data=data, headers=headers), timeout=600) as response:
        return json.load(response)


def few_shot_examples():
    train = load_from_disk(str(ROOT / "data/art/train"))
    examples = train.shuffle(seed=42).select(range(5))
    return "\n\n".join(
        ("Observation 1: {observation_1}\nObservation 2: {observation_2}\n"
         "Hypothesis 1: {hypothesis_1}\nHypothesis 2: {hypothesis_2}\n"
         "Answer: {label}").format(**row)
        for row in examples
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--effort", choices=["off", "xhigh"], default="off")
    args = parser.parse_args()

    template = args.prompt.read_text(encoding="utf-8")
    examples = few_shot_examples() if "{examples}" in template else ""
    validation = load_from_disk(str(ROOT / "data/art/validation"))
    models = request("/v1/models")["data"]
    if len(models) != 1:
        raise RuntimeError("Expected exactly one model on the Strata server")
    served_model = models[0]["id"]
    props = request("/props")
    config = {
        "model": MODEL, "served_model": served_model, "engine": "Strata",
        "engine_version": props.get("engine_version", props.get("version")),
        "quantization": "Compact", "temperature": 0, "effort": args.effort,
        "max_tokens": MAX_TOKENS, "prompt": args.prompt.name,
        "prompt_template": template, "few_shot_examples": examples,
        "split": "validation", "n_examples": len(validation),
    }
    directory = ROOT / "outputs/llm"
    directory.mkdir(parents=True, exist_ok=True)
    correct = invalid = prompt_tokens = completion_tokens = 0
    usage_available = True
    with wandb.init(project="nlp-2", name=f"llm-{args.prompt.stem}-{args.effort}", config=config) as run:
        start = perf_counter()
        path = directory / f"{run.id}.jsonl"
        with path.open("w", encoding="utf-8") as file, tqdm(validation) as progress:
            for i, row in enumerate(progress, 1):
                prompt = template.format(examples=examples, **row)
                response = request("/v1/chat/completions", {
                    "model": served_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0, "reasoning_effort": args.effort,
                    "max_tokens": MAX_TOKENS, "stream": False,
                })
                choice = response["choices"][0]
                text = choice["message"].get("content") or ""
                prediction = parse_answer(text)
                correct += prediction == row["label"]
                invalid += prediction is None
                usage = response.get("usage") or {}
                if "prompt_tokens" in usage and "completion_tokens" in usage:
                    prompt_tokens += usage["prompt_tokens"]
                    completion_tokens += usage["completion_tokens"]
                else:
                    usage_available = False
                file.write(json.dumps({"index": i - 1, "label": row["label"],
                                       "prediction": prediction, "response": text,
                                       "finish_reason": choice.get("finish_reason"),
                                       "usage": usage}, ensure_ascii=False) + "\n")
                file.flush()
                progress.set_postfix(acc=f"{correct/i:.4f}", invalid=invalid)
        metrics = {"val/accuracy": correct / len(validation),
                   "val/invalid_rate": invalid / len(validation),
                   "inference_seconds": perf_counter() - start}
        if usage_available:
            metrics.update(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        run.log(metrics)
        print(metrics)
        print(f"Predictions: {path}")


if __name__ == "__main__":
    main()
