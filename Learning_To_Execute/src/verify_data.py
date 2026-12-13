
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

SPLITS = ["train", "validation", "test"]

all_inputs = {}
all_chars = set()

for split in SPLITS:
    path = DATA_DIR / f"{split}.jsonl"

    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    counts = Counter(row["task"] for row in rows)

    assert len(rows) > 0
    assert all(
        set(row) == {
            "task", "input_text",
            "target_text", "model_input"
        }
        for row in rows
    )

    inputs = set()

    for row in rows:
        assert row["target_text"] != ""

        if row["task"] == "double":
            x = row["input_text"]

            assert row["target_text"] == x + x
            assert row["model_input"] == f"double:{x}"

        inputs.add(row["model_input"])

        all_chars.update(row["model_input"])
        all_chars.update(row["target_text"])

    all_inputs[split] = inputs

    print(f"\n{split.upper()}: {len(rows)} samples")
    for task, count in sorted(counts.items()):
        print(f"  {task}: {count}")

# Kiểm tra trùng input giữa các tập.
for i in range(len(SPLITS)):
    for j in range(i + 1, len(SPLITS)):
        overlap = (
            all_inputs[SPLITS[i]]
            & all_inputs[SPLITS[j]]
        )

        print(
            f"Overlap {SPLITS[i]} - {SPLITS[j]}: "
            f"{len(overlap)}"
        )

        assert len(overlap) == 0

print("\nCharacter vocabulary:", len(all_chars))
print("Characters:", repr("".join(sorted(all_chars))))
print("\nALL CHECKS PASSED!")
