
import json
from pathlib import Path
from collections import Counter, defaultdict
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

SPLITS = ["train", "validation", "test"]

TASKS = [
    "copy",
    "double",
    "reverse",
    "program",
    "control",
    "addition"
]


def load_jsonl(path):
    rows = []

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"JSON lỗi tại {path}, dòng {line_number}: {e}"
                )

    return rows


def get_sample_key(row):
    return (
        row.get("model_input")
        or f'{row.get("task", "")}:{row.get("input_text", "")}'
    )


def length_stats(values):
    if not values:
        return "N/A"

    return (
        f"min={min(values)}, "
        f"median={median(values):.1f}, "
        f"max={max(values)}"
    )


def audit_split(split, rows):
    print("\n" + "=" * 75)
    print(f"SPLIT: {split.upper()}")
    print("=" * 75)

    counts = Counter(row.get("task") for row in rows)

    print("Total samples:", len(rows))

    print("\nTask distribution:")

    for task in TASKS:
        print(f"  {task:10s}: {counts.get(task, 0):,}")

    unknown_tasks = set(counts) - set(TASKS)

    if unknown_tasks:
        print("WARNING - Unknown tasks:", unknown_tasks)

    # Length statistics
    grouped = defaultdict(list)

    all_characters = set()
    duplicate_keys = Counter()

    for row in rows:
        task = row.get("task", "unknown")

        input_text = row.get("input_text", "")
        target_text = row.get("target_text", "")
        model_input = row.get("model_input", "")

        grouped[task].append({
            "input_length": len(input_text),
            "target_length": len(target_text)
        })

        all_characters.update(input_text)
        all_characters.update(target_text)

        duplicate_keys[get_sample_key(row)] += 1

    print("\nSequence length statistics:")

    for task in TASKS:
        samples = grouped.get(task, [])

        if not samples:
            continue

        input_lengths = [
            x["input_length"] for x in samples
        ]

        target_lengths = [
            x["target_length"] for x in samples
        ]

        print(f"\n  Task: {task}")

        print(
            "    Input :",
            length_stats(input_lengths)
        )

        print(
            "    Target:",
            length_stats(target_lengths)
        )

    duplicated = sum(
        count - 1
        for count in duplicate_keys.values()
        if count > 1
    )

    print("\nDuplicate model_input samples:", duplicated)

    print("Unique data characters:", len(all_characters))
    print("Characters:", "".join(sorted(all_characters)))

    # Print representative samples
    print("\nRepresentative samples:")

    shown = set()

    for row in rows:
        task = row.get("task")

        if task in shown:
            continue

        shown.add(task)

        print(f"\n  [{task}]")
        print("  Input :", repr(row.get("input_text")))
        print("  Target:", repr(row.get("target_text")))
        print("  Model :", repr(row.get("model_input")))

        if len(shown) == len(TASKS):
            break


def check_task_rules(rows):
    print("\n" + "=" * 75)
    print("BASIC TASK CONSISTENCY CHECKS")
    print("=" * 75)

    results = defaultdict(lambda: [0, 0])

    for row in rows:
        task = row.get("task")
        source = row.get("input_text", "")
        target = row.get("target_text", "")

        if task == "copy":
            valid = source == target

        elif task == "double":
            valid = target == source + source

        elif task == "reverse":
            valid = target == source[::-1]

        else:
            # Program, Control, Addition require
            # task-specific execution verification.
            continue

        results[task][1] += 1

        if valid:
            results[task][0] += 1

    for task in ["copy", "double", "reverse"]:
        correct, total = results[task]

        if total == 0:
            print(f"{task}: NO DATA")
        else:
            print(
                f"{task}: {correct}/{total} "
                f"({correct / total:.2%}) PASS"
            )


def check_split_overlap(all_splits):
    print("\n" + "=" * 75)
    print("CROSS-SPLIT LEAKAGE CHECK")
    print("=" * 75)

    key_sets = {}

    for split, rows in all_splits.items():
        key_sets[split] = {
            get_sample_key(row)
            for row in rows
        }

    pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test")
    ]

    has_leakage = False

    for a, b in pairs:
        overlap = key_sets[a] & key_sets[b]

        print(f"{a} vs {b}: {len(overlap)} overlaps")

        if overlap:
            has_leakage = True

            print("Examples:")
            for item in list(overlap)[:5]:
                print(" ", repr(item))

    if not has_leakage:
        print("\nPASS: No cross-split model_input overlap.")
    else:
        print("\nWARNING: Cross-split overlap detected.")


def main():
    print("=" * 75)
    print("LTE DATASET AUDIT")
    print("=" * 75)

    all_splits = {}

    for split in SPLITS:
        path = DATA_DIR / f"{split}.jsonl"

        if not path.exists():
            raise FileNotFoundError(path)

        rows = load_jsonl(path)

        all_splits[split] = rows

        audit_split(split, rows)

    combined = []

    for rows in all_splits.values():
        combined.extend(rows)

    check_task_rules(combined)
    check_split_overlap(all_splits)

    print("\n" + "=" * 75)
    print("DATASET AUDIT COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
