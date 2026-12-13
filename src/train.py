import argparse

import torch
import wandb
from torch.utils.data import DataLoader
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

    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = {key: value.to("cuda") for key, value in batch.items()}
            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(**batch)

            if training:
                output.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            labels = batch["labels"]
            total_loss += output.loss.item() * labels.size(0)
            correct += (output.logits.argmax(dim=-1) == labels).sum().item()
            count += labels.size(0)

    return total_loss / count, correct / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--lr", type=float)
    args = parser.parse_args()
    lr = args.lr if args.lr is not None else (2e-5 if args.pretrained else 1e-4)

    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collator = DataCollatorWithPadding(tokenizer)
    train = DataLoader(load_data(tokenizer, "train"), batch_size=256,
                       shuffle=True, collate_fn=collator)
    val = DataLoader(load_data(tokenizer, "validation"), batch_size=256,
                     collate_fn=collator)
    model = build_model(args.pretrained).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = 30 * len(train)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    name = "pretrained" if args.pretrained else "random"
    with wandb.init(project="nlp-2", name=f"{name}-lr{lr:g}", config={
        "model": MODEL_NAME, "pretrained": args.pretrained, "learning_rate": lr,
        "batch_size": 256, "epochs": 30, "patience": 7, "seed": 42,
        "optimizer": "AdamW", "weight_decay": 0.01, "precision": "bf16",
        "scheduler": "linear", "warmup_ratio": 0.1, "max_grad_norm": 1.0,
    }) as run:
        checkpoint = ROOT / "checkpoints" / f"{run.id}.pt"
        checkpoint.parent.mkdir(exist_ok=True)
        best_accuracy = -1.0
        stale_epochs = 0

        for epoch in range(1, 31):
            train_loss, train_acc = run_epoch(model, train, optimizer, scheduler)
            val_loss, val_acc = run_epoch(model, val)
            run.log({"epoch": epoch, "train/loss": train_loss,
                     "train/accuracy": train_acc, "val/loss": val_loss,
                     "val/accuracy": val_acc, "lr": scheduler.get_last_lr()[0]})
            print(f"Epoch {epoch}: train loss={train_loss:.4f}, acc={train_acc:.4f}; "
                  f"val loss={val_loss:.4f}, acc={val_acc:.4f}", flush=True)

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

        print(f"Best validation accuracy: {best_accuracy:.4f}; checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
