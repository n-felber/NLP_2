import torch
from transformers import AutoTokenizer, DataCollatorWithPadding

from src.data import MODEL_NAME, load_data
from src.model import build_model


def benchmark(batch):
    torch.cuda.reset_peak_memory_stats()
    model = build_model(pretrained=False).to("cuda")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    batch = {key: value.to("cuda") for key, value in batch.items()}

    # The first step initializes AdamW states; the second includes them throughout.
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1024**3


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train = load_data(tokenizer, "train")
    collator = DataCollatorWithPadding(tokenizer)
    lengths = [len(ids) for ids in train["input_ids"]]
    longest = sorted(range(len(train)), key=lengths.__getitem__, reverse=True)

    for batch_size in (32, 64, 128, 256):
        batch = collator([train[i] for i in longest[:batch_size]])
        torch.cuda.empty_cache()
        try:
            peak = benchmark(batch)
        except torch.cuda.OutOfMemoryError:
            print(f"Batch size {batch_size}: out of memory", flush=True)
            break
        print(f"Batch size {batch_size}: {peak:.2f} GiB peak allocated", flush=True)
