
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed"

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
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Lỗi JSON tại {path}, dòng {line_number}: {e}"
                )

    return rows


def normalize_double(row):
    """
    Chuẩn hóa dữ liệu Double về định nghĩa:
        Input:  X
        Target: XX

    Hỗ trợ hai định dạng đầu vào:
        1. input_text = X;X
        2. input_text = X

    Không tự động chấp nhận dữ liệu không nhất quán.
    """

    input_text = row["input_text"]
    target_text = row["target_text"]

    # Trường hợp 1: Input có định dạng X;X
    if ";" in input_text:
        parts = input_text.split(";")

        if len(parts) != 2:
            raise ValueError(
                f"Double input không hợp lệ: {input_text}"
            )

        left, right = parts

        if left != right:
            raise ValueError(
                f"Hai chuỗi Double không giống nhau: {row}"
            )

        x = left

    # Trường hợp 2: Input đã ở dạng X
    else:
        x = input_text

    if not x:
        raise ValueError(f"Double input rỗng: {row}")

    expected_target = x + x

    # Kiểm tra target trước khi chuẩn hóa.
    # Nếu target đang là X hoặc XX đều có thể xử lý.
    if target_text not in (x, expected_target):
        raise ValueError(
            f"Double target không khớp với input.\n"
            f"Input: {x}\n"
            f"Target hiện tại: {target_text}\n"
            f"Target mong đợi: {expected_target}"
        )

    return {
        "task": "double",
        "input_text": x,
        "target_text": expected_target,
        "model_input": f"double:{x}"
    }

def normalize_row(row):
    required = {
        "task",
        "input_text",
        "target_text",
        "model_input"
    }

    if not required.issubset(row):
        raise ValueError(f"Thiếu trường dữ liệu: {row}")

    if row["task"] not in TASKS:
        raise ValueError(f"Tác vụ không hợp lệ: {row['task']}")

    if row["task"] == "double":
        return normalize_double(row)

    # Giữ nguyên năm tác vụ còn lại.
    return row


def save_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    statistics = {}

    for split in SPLITS:
        source = RAW_DIR / f"{split}.jsonl"
        destination = OUTPUT_DIR / f"{split}.jsonl"

        if not source.exists():
            raise FileNotFoundError(source)

        original_rows = load_jsonl(source)

        processed_rows = [
            normalize_row(row)
            for row in original_rows
        ]

        save_jsonl(processed_rows, destination)

        counts = Counter(
            row["task"] for row in processed_rows
        )

        statistics[split] = {
            "total": len(processed_rows),
            "tasks": dict(counts)
        }

        print(f"\n{split.upper()}")
        print("Total:", len(processed_rows))

        for task in TASKS:
            print(f"{task}: {counts[task]}")

    # Lưu thống kê.
    stats_path = OUTPUT_DIR / "dataset_stats.json"

    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(
            statistics,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nHoàn thành chuẩn hóa dữ liệu!")
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
