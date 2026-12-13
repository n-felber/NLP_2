import argparse
import math
from random import Random
from time import perf_counter

import torch
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
    set_seed,
)

from src.data import MODEL_NAME, ROOT, load_data
from src.model import build_model


def run_epoch(model, loader, optimizer=None, scheduler=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0

    with torch.set_grad_enabled(training), tqdm(
        loader, desc="Training" if training else "Validation"
    ) as progress:
        for batch in progress:
            batch = {key: value.to("cuda") for key, value in batch.items()}
            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(**batch)

            loss_value = output.loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError("Non-finite loss")

            if training:
                output.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            labels = batch["labels"]
            total_loss += loss_value * labels.size(0)
            correct += (output.logits.argmax(dim=-1) == labels).sum().item()
            count += labels.size(0)
            progress.set_postfix(loss=f"{total_loss / count:.4f}",
                                 acc=f"{correct / count:.4f}", refresh=False)

    return total_loss / count, correct / count


def training_subset(dataset):
    labels = dataset["labels"]
    groups = [[i for i, label in enumerate(labels) if label == c] for c in (0, 1)]
    size = int(0.3 * len(dataset))
    first_size = round(size * len(groups[0]) / len(dataset))
    rng = Random(42)
    indices = rng.sample(groups[0], first_size) + rng.sample(groups[1], size - first_size)
    rng.shuffle(indices)
    return dataset.select(indices)


def train_model(pretrained, lr=None, weight_decay=0.01, hidden_dropout=0.1,
                classifier_dropout=0.1, warmup_ratio=0.1, subset=False, run_name=None):
    lr = lr if lr is not None else (2e-5 if pretrained else 1e-4)

    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collator = DataCollatorWithPadding(tokenizer)
    train_data = load_data(tokenizer, "train")
    if subset:
        train_data = training_subset(train_data)
    train = DataLoader(train_data, batch_size=256, shuffle=True, collate_fn=collator)
    val = DataLoader(load_data(tokenizer, "validation"), batch_size=256,
                     collate_fn=collator)
    model = build_model(pretrained, hidden_dropout, classifier_dropout).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = 30 * len(train)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )

    name = "pretrained" if pretrained else "random"
    with wandb.init(project="nlp-2", name=run_name or f"{name}-lr{lr:g}", config={
        "model": MODEL_NAME, "pretrained": pretrained, "learning_rate": lr,
        "batch_size": 256, "epochs": 30, "patience": 7, "seed": 42,
        "optimizer": "AdamW", "weight_decay": weight_decay, "precision": "bf16",
        "hidden_dropout": hidden_dropout, "classifier_dropout": classifier_dropout,
        "train_fraction": 0.3 if subset else 1.0, "train_examples": len(train_data),
        "scheduler": "linear", "warmup_ratio": warmup_ratio, "max_grad_norm": 1.0,
    }) as run:
        checkpoint = ROOT / "checkpoints" / f"{run.id}.pt"
        checkpoint.parent.mkdir(exist_ok=True)
        best_accuracy = -1.0
        stale_epochs = 0

        training_start = perf_counter()
        for epoch in range(1, 31):
            start = perf_counter()
            train_loss, train_acc = run_epoch(model, train, optimizer, scheduler)
            val_loss, val_acc = run_epoch(model, val)
            elapsed = perf_counter() - start
            remaining = (perf_counter() - training_start) / epoch * (30 - epoch)
            run.log({"epoch": epoch, "train/loss": train_loss,
                     "train/accuracy": train_acc, "val/loss": val_loss,
                     "val/accuracy": val_acc, "lr": scheduler.get_last_lr()[0]})
            print(f"Epoch {epoch}/30: train loss={train_loss:.4f}, acc={train_acc:.4f}; "
                  f"val loss={val_loss:.4f}, acc={val_acc:.4f}; "
                  f"time={elapsed / 60:.2f} min; "
                  f"ETA to 30 epochs={remaining / 60:.2f} min", flush=True)

            if val_acc > best_accuracy:
                best_accuracy = val_acc
                stale_epochs = 0
                torch.save(model.state_dict(), checkpoint)
                run.summary["best_val_accuracy"] = val_acc
                run.summary["best_epoch"] = epoch
            else:
                stale_epochs += 1
                if stale_epochs >= 7:
                    break

        print(f"Total training time: {(perf_counter() - training_start) / 60:.2f} min",
              flush=True)
        print(f"Best validation accuracy: {best_accuracy:.4f}; checkpoint: {checkpoint}")

    return best_accuracy, str(checkpoint)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--lr", type=float)
    args = parser.parse_args()
    train_model(args.pretrained, lr=args.lr)


if __name__ == "__main__":
    main()
