
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import CharTokenizer


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

BATCH_SIZE = 32

TASK_TO_ID = {
    "copy": 0,
    "double": 1,
    "reverse": 2,
    "program": 3,
    "control": 4,
    "addition": 5
}

ID_TO_TASK = {v: k for k, v in TASK_TO_ID.items()}


class LTEDataset(Dataset):

    def __init__(self, split, tokenizer, task=None):

        path = DATA_DIR / f"{split}.jsonl"

        self.tokenizer = tokenizer
        self.rows = []
        self.task = task

        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                row = json.loads(line)

                if task is not None and row["task"] != task:
                    continue

                if row["task"] not in TASK_TO_ID:
                    raise ValueError(
                        f"Unknown task: {row['task']}"
                    )

                self.rows.append(row)

        if not self.rows:
            raise ValueError(
                f"No data found for split={split}, task={task}"
            )

        print(
            f"Loaded {split}: {len(self.rows)} samples"
            + (f" | task={task}" if task else " | all tasks")
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        source = self.tokenizer.encode(row["model_input"])
        target = self.tokenizer.encode(row["target_text"])

        src_ids = (
            [self.tokenizer.bos_id]
            + source
            + [self.tokenizer.eos_id]
        )

        decoder_input = (
            [self.tokenizer.bos_id]
            + target
        )

        labels = (
            target
            + [self.tokenizer.eos_id]
        )

        return {
            "src_ids": src_ids,
            "decoder_input": decoder_input,
            "labels": labels,
            "task": row["task"],
            "task_id": TASK_TO_ID[row["task"]],
            "input_text": row["input_text"],
            "target_text": row["target_text"]
        }


def collate_fn(batch, pad_id):

    def pad_sequences(key):

        sequences = [item[key] for item in batch]
        max_len = max(map(len, sequences))

        return torch.tensor(
            [
                seq + [pad_id] * (max_len - len(seq))
                for seq in sequences
            ],
            dtype=torch.long
        )

    return {
        "src_ids": pad_sequences("src_ids"),
        "decoder_input": pad_sequences("decoder_input"),
        "labels": pad_sequences("labels"),

        "tasks": [x["task"] for x in batch],

        "task_ids": torch.tensor(
            [x["task_id"] for x in batch],
            dtype=torch.long
        ),

        "input_texts": [x["input_text"] for x in batch],
        "target_texts": [x["target_text"] for x in batch]
    }


def create_dataloader(
    split,
    tokenizer,
    batch_size=BATCH_SIZE,
    shuffle=False,
    task=None
):

    dataset = LTEDataset(
        split=split,
        tokenizer=tokenizer,
        task=task
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: collate_fn(
            batch,
            tokenizer.pad_id
        ),
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


if __name__ == "__main__":

    tokenizer = CharTokenizer.load(
        DATA_DIR / "vocab.json"
    )

    train_loader = create_dataloader(
        "train",
        tokenizer,
        batch_size=32,
        shuffle=True,
        task=None
    )

    batch = next(iter(train_loader))

    print("Encoder:", batch["src_ids"].shape)
    print("Decoder:", batch["decoder_input"].shape)
    print("Labels:", batch["labels"].shape)
    print("Task IDs:", batch["task_ids"])
    print("Tasks:", batch["tasks"])

    print("\nMulti-task DataLoader test PASSED!")
