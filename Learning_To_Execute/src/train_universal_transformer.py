
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

try:
    from src.dataset import create_dataloader, TASK_TO_ID
    from src.tokenizer import CharTokenizer
    from src.models.universal_transformer import UniversalTransformer
except ModuleNotFoundError:
    from dataset import create_dataloader, TASK_TO_ID
    from tokenizer import CharTokenizer
    from models.universal_transformer import UniversalTransformer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VOCAB_PATH = PROJECT_ROOT / "data" / "processed" / "vocab.json"

TASK_NAMES = [
    "copy",
    "double",
    "reverse",
    "program",
    "control",
    "addition",
]

CHECKPOINT_DIR = (
    PROJECT_ROOT / "checkpoints" / "multitask" / "universal_transformer"
)
LOG_DIR = (
    PROJECT_ROOT / "logs" / "multitask" / "universal_transformer"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-task Universal Transformer training for LTE tasks"
    )

    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")


    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = torch.cuda.is_available()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.set_float32_matmul_precision("high")


def load_tokenizer():
    if not VOCAB_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy vocabulary: {VOCAB_PATH}"
        )

    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    if isinstance(vocab, dict) and "vocab" in vocab:
        vocab = vocab["vocab"]

    return CharTokenizer(vocab)


def move_batch_to_device(batch, device):
    result = {}

    for key, value in batch.items():
        if torch.is_tensor(value):
            result[key] = value.to(
                device,
                non_blocking=True,
            )
        else:
            result[key] = value

    return result


def get_token_count(labels, pad_id):
    return int(labels.ne(pad_id).sum().item())



def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    pad_id,
    amp_enabled,
    grad_accum,
    grad_clip,
    epoch_desc="Training",
):
    model.train()

    total_loss = 0.0
    total_tokens = 0
    optimizer_steps = 0

    optimizer.zero_grad(set_to_none=True)

    pending_batches = []

    progress_bar = tqdm(
        loader,
        total=len(loader),
        desc=epoch_desc,
        unit="batch",
        dynamic_ncols=True,
        leave=True,
    )

    def process_group(group):
        nonlocal total_loss
        nonlocal total_tokens
        nonlocal optimizer_steps

        group_tokens = sum(
            get_token_count(batch["labels"], pad_id)
            for batch in group
        )

        if group_tokens == 0:
            return

        for cpu_batch in group:
            batch = move_batch_to_device(cpu_batch, device)

            with torch.amp.autocast(
                device_type="cuda",
                enabled=amp_enabled,
            ):
                logits = model(
                    batch["src_ids"],
                    batch["decoder_input"],
                    batch["task_ids"],
                )

                loss_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    batch["labels"].reshape(-1),
                    ignore_index=pad_id,
                    reduction="sum",
                )

                normalized_loss = loss_sum / group_tokens

            scaler.scale(normalized_loss).backward()

            total_loss += loss_sum.detach().item()
            total_tokens += get_token_count(
                batch["labels"],
                pad_id,
            )

            del logits, loss_sum, normalized_loss, batch

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            grad_clip,
        )

        scaler.step(optimizer)
        scaler.update()

        optimizer.zero_grad(set_to_none=True)

        optimizer_steps += 1

    for cpu_batch in progress_bar:
        pending_batches.append(cpu_batch)

        if len(pending_batches) == grad_accum:
            process_group(pending_batches)
            pending_batches = []

            current_loss = (
                total_loss / max(total_tokens, 1)
            )

            progress_bar.set_postfix({
                "loss": f"{current_loss:.4f}",
                "opt_steps": optimizer_steps,
                "lr": f"{optimizer.param_groups[0]['lr']:.6f}",
            })

    # Xử lý nhóm batch cuối nếu chưa đủ grad_accum
    if pending_batches:
        process_group(pending_batches)

        current_loss = (
            total_loss / max(total_tokens, 1)
        )

        progress_bar.set_postfix({
            "loss": f"{current_loss:.4f}",
            "opt_steps": optimizer_steps,
            "lr": f"{optimizer.param_groups[0]['lr']:.6f}",
        })

    progress_bar.close()

    average_loss = total_loss / max(total_tokens, 1)

    return {
        "loss": average_loss,
        "tokens": total_tokens,
        "optimizer_steps": optimizer_steps,
    }



@torch.no_grad()
def validate(
    model,
    loader,
    device,
    pad_id,
    amp_enabled,
    epoch_desc="Validation",
):
    model.eval()

    task_loss_sums = {
        task: 0.0 for task in TASK_NAMES
    }

    task_token_counts = {
        task: 0 for task in TASK_NAMES
    }

    id_to_task = {
        task_id: task
        for task, task_id in TASK_TO_ID.items()
    }

    progress_bar = tqdm(
        loader,
        total=len(loader),
        desc=epoch_desc,
        unit="batch",
        dynamic_ncols=True,
        leave=True,
    )

    for cpu_batch in progress_bar:
        batch = move_batch_to_device(cpu_batch, device)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=amp_enabled,
        ):
            logits = model(
                batch["src_ids"],
                batch["decoder_input"],
                batch["task_ids"],
            )

        batch_size, target_length, vocab_size = logits.shape

        token_losses = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            batch["labels"].reshape(-1),
            ignore_index=pad_id,
            reduction="none",
        ).reshape(batch_size, target_length)

        valid_tokens = batch["labels"].ne(pad_id)

        sample_loss_sums = (
            token_losses * valid_tokens
        ).sum(dim=1)

        sample_token_counts = valid_tokens.sum(dim=1)

        for task_id, task_name in id_to_task.items():
            mask = batch["task_ids"].eq(task_id)

            if not mask.any():
                continue

            task_loss_sums[task_name] += (
                sample_loss_sums[mask].sum().item()
            )

            task_token_counts[task_name] += (
                sample_token_counts[mask].sum().item()
            )

        # Hiển thị loss validation tạm tính
        current_losses = [
            task_loss_sums[task] / task_token_counts[task]
            for task in TASK_NAMES
            if task_token_counts[task] > 0
        ]

        current_macro_loss = (
            sum(current_losses) / len(current_losses)
            if current_losses
            else 0.0
        )

        progress_bar.set_postfix({
            "macro_loss": f"{current_macro_loss:.4f}"
        })

        del logits, token_losses, batch

    progress_bar.close()

    task_losses = {}

    for task in TASK_NAMES:
        count = task_token_counts[task]

        task_losses[task] = (
            task_loss_sums[task] / count
            if count > 0
            else None
        )

    available_losses = [
        value
        for value in task_losses.values()
        if value is not None
    ]

    macro_loss = (
        sum(available_losses) / len(available_losses)
        if available_losses
        else float("inf")
    )

    return {
        "macro_loss": macro_loss,
        "task_losses": task_losses,
        "task_token_counts": task_token_counts,
    }



def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
        )


def main():
    args = parse_args()
    set_seed(args.seed)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    amp_enabled = (
        device.type == "cuda" and not args.no_amp
    )

    print("=" * 70)
    print("MULTI-TASK UNIVERSAL TRANSFORMER TRAINING")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"AMP: {amp_enabled}")
    print(f"Tasks: {TASK_NAMES}")
    print(f"Epochs: {args.epochs}")
    print(f"Micro batch: {args.batch_size}")
    print(f"Gradient accumulation: {args.grad_accum}")
    print(
        f"Effective batch: "
        f"{args.batch_size * args.grad_accum}"
    )

    tokenizer = load_tokenizer()

    vocab_size = len(tokenizer.vocab)
    pad_id = tokenizer.pad_id

    print(f"Vocabulary size: {vocab_size}")
    print(f"PAD ID: {pad_id}")

    train_loader = create_dataloader(
        split="train",
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        shuffle=True,
        task=None,
    )

    validation_loader = create_dataloader(
        split="validation",
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        shuffle=False,
        task=None,
    )

    model = UniversalTransformer(
        vocab_size=vocab_size,
        pad_id=pad_id,
        d_model=128,
        n_heads=4,
        max_steps=8,
        dropout=0.1,
        dim_feedforward=512,
        max_len=2048,
        num_tasks=len(TASK_NAMES),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    history = {
        "model": "UniversalTransformer",
        "training_mode": "multi_task",
        "tasks": TASK_NAMES,
        "task_to_id": TASK_TO_ID,
        "config": vars(args),
        "model_config": {
            "d_model": 128,
            "n_heads": 4,
            "max_steps": 8,
            "dim_feedforward": 512,
            "dropout": 0.1,
            "num_tasks": len(TASK_NAMES),
        },
        "epochs": [],
    }

    best_checkpoint_path = CHECKPOINT_DIR / "best.pt"
    last_checkpoint_path = CHECKPOINT_DIR / "last.pt"
    history_path = LOG_DIR / "training_history.json"

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()

        train_result = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            pad_id=pad_id,
            amp_enabled=amp_enabled,
            grad_accum=args.grad_accum,
            grad_clip=args.grad_clip,
            epoch_desc=f"Epoch {epoch}/{args.epochs} [Train]",
        )

        val_result = validate(
            model=model,
            loader=validation_loader,
            device=device,
            pad_id=pad_id,
            amp_enabled=amp_enabled,
            epoch_desc=f"Epoch {epoch}/{args.epochs} [Validation]",
        )

        scheduler.step(val_result["macro_loss"])

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - start_time

        print("\n" + "=" * 70)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Time: {elapsed:.1f}s"
        )
        print(f"Train loss: {train_result['loss']:.6f}")
        print(
            f"Validation macro loss: "
            f"{val_result['macro_loss']:.6f}"
        )

        for task in TASK_NAMES:
            value = val_result["task_losses"][task]

            if value is not None:
                print(f"  {task:10s}: {value:.6f}")
            else:
                print(f"  {task:10s}: N/A")

        print(f"Learning rate: {current_lr:.8f}")

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "train_tokens": train_result["tokens"],
            "optimizer_steps": train_result["optimizer_steps"],
            "validation_macro_loss": val_result["macro_loss"],
            "validation_task_losses": val_result["task_losses"],
            "learning_rate": current_lr,
            "elapsed_seconds": elapsed,
        }

        history["epochs"].append(epoch_record)

        checkpoint = {
            "epoch": epoch,
            "model_name": "UniversalTransformer",
            "training_mode": "multi_task",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_loss": min(
                best_val_loss,
                val_result["macro_loss"],
            ),
            "task_to_id": TASK_TO_ID,
            "num_tasks": len(TASK_NAMES),
            "config": vars(args),
            "model_config": history["model_config"],
        }

        torch.save(checkpoint, last_checkpoint_path)

        if val_result["macro_loss"] < best_val_loss:
            best_val_loss = val_result["macro_loss"]
            epochs_without_improvement = 0

            checkpoint["best_val_loss"] = best_val_loss
            torch.save(checkpoint, best_checkpoint_path)

            print(
                f"<BEST> Saved: {best_checkpoint_path}"
            )
        else:
            epochs_without_improvement += 1

            print(
                f"No improvement: "
                f"{epochs_without_improvement}/{args.patience}"
            )

        history["best_val_loss"] = best_val_loss
        history["best_epoch"] = (
            epoch if epochs_without_improvement == 0
            else history.get("best_epoch", None)
        )

        save_json(history, history_path)

        if epochs_without_improvement >= args.patience:
            print("\nEarly stopping triggered.")
            break

    print("\n" + "=" * 70)
    print("UNIVERSAL TRANSFORMER MULTI-TASK TRAINING COMPLETED")
    print("=" * 70)
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Best checkpoint: {best_checkpoint_path}")
    print(f"History: {history_path}")


if __name__ == "__main__":
    main()
