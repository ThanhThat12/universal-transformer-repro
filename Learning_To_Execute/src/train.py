
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader

from tokenizer import CharTokenizer
from dataset import create_dataloader
from src.models.universal_transformer import UniversalTransformer


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
CHECKPOINT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

D_MODEL = 128
N_HEADS = 4
MAX_STEPS = 8
DROPOUT = 0.1

MAX_EPOCHS = 30

MICRO_BATCH_SIZE = 8
EFFECTIVE_BATCH_SIZE = 32
ACCUMULATION_STEPS = (
    EFFECTIVE_BATCH_SIZE // MICRO_BATCH_SIZE
)

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.00001

GRAD_CLIP = 1.0
PATIENCE = 5

NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = DEVICE.type == "cuda"


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 3. DATA HELPERS
# ============================================================

def get_token_count(batch, pad_id):

    return batch["labels"].ne(pad_id).sum().item()


def get_batch_groups(loader, group_size):
    """
    Gom các micro-batch thành một nhóm gradient accumulation.
    """

    iterator = iter(loader)

    while True:

        group = []

        for _ in range(group_size):

            try:
                group.append(next(iterator))
            except StopIteration:
                break

        if not group:
            break

        yield group


# ============================================================
# 4. TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler,
    tokenizer,
    epoch
):

    model.train()

    total_loss = 0.0
    total_tokens = 0

    optimizer.zero_grad(set_to_none=True)

    groups = get_batch_groups(
        loader,
        ACCUMULATION_STEPS
    )

    for step, group in enumerate(groups, 1):

        # Tổng số token hợp lệ trong nhóm.
        group_tokens = sum(
            get_token_count(batch, tokenizer.pad_id)
            for batch in group
        )

        if group_tokens == 0:
            continue

        for batch in group:

            src_ids = batch["src_ids"].to(DEVICE)
            decoder_input = batch["decoder_input"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            token_count = get_token_count(
                batch, tokenizer.pad_id
            )

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                logits = model(
                    src_ids,
                    decoder_input
                )

                loss_sum = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1)
                )

                # Chuẩn hóa theo tổng token của cả nhóm.
                loss = loss_sum / group_tokens

            scaler.scale(loss).backward()

            total_loss += loss_sum.detach().item()
            total_tokens += token_count

        # Unscale trước khi clipping gradient.
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP
        )

        scaler.step(optimizer)
        scaler.update()

        optimizer.zero_grad(set_to_none=True)

        if step % 100 == 0:

            current_loss = (
                total_loss / max(total_tokens, 1)
            )

            print(
                f"Epoch {epoch:02d} | "
                f"Update {step:04d} | "
                f"Train Loss: {current_loss:.6f}"
            )

    epoch_loss = total_loss / max(total_tokens, 1)

    return epoch_loss


# ============================================================
# 5. VALIDATION
# ============================================================

@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    tokenizer
):

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for batch in loader:

        src_ids = batch["src_ids"].to(DEVICE)
        decoder_input = batch["decoder_input"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP
        ):

            logits = model(
                src_ids,
                decoder_input
            )

            loss_sum = criterion(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1)
            )

        valid_tokens = get_token_count(
            batch, tokenizer.pad_id
        )

        total_loss += loss_sum.item()
        total_tokens += valid_tokens

    return total_loss / max(total_tokens, 1)


# ============================================================
# 6. MAIN
# ============================================================

def main():

    set_seed(SEED)

    print("=" * 70)
    print("UNIVERSAL TRANSFORMER - LTE TRAINING")
    print("=" * 70)

    print("Device:", DEVICE)
    print("AMP:", USE_AMP)
    print("Micro batch:", MICRO_BATCH_SIZE)
    print("Effective batch:", EFFECTIVE_BATCH_SIZE)
    print("Accumulation steps:", ACCUMULATION_STEPS)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------------
    # Load tokenizer
    # --------------------------------------------------------

    tokenizer = CharTokenizer.load(
        DATA_DIR / "vocab.json"
    )

    vocab_size = len(tokenizer.vocab)

    print("Vocabulary size:", vocab_size)

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    train_loader = create_dataloader(
        "train",
        tokenizer,
        batch_size=MICRO_BATCH_SIZE,
        shuffle=True
    )

    validation_loader = create_dataloader(
        "validation",
        tokenizer,
        batch_size=MICRO_BATCH_SIZE,
        shuffle=False
    )

    # --------------------------------------------------------
    # Initialize model
    # --------------------------------------------------------

    model = UniversalTransformer(
        vocab_size=vocab_size,
        pad_id=tokenizer.pad_id,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        max_steps=MAX_STEPS,
        dropout=DROPOUT
    ).to(DEVICE)

    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", f"{total_params:,}")

    # --------------------------------------------------------
    # Optimizer and loss
    # --------------------------------------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=tokenizer.pad_id,
        reduction="sum"
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    # --------------------------------------------------------
    # Training state
    # --------------------------------------------------------

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    history = []

    best_checkpoint = (
        CHECKPOINT_DIR / "ut_lte_best.pt"
    )

    history_path = (
        LOG_DIR / "training_history.json"
    )

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(1, MAX_EPOCHS + 1):

        start_time = time.time()

        print("\n" + "=" * 70)
        print(f"EPOCH {epoch}/{MAX_EPOCHS}")
        print("=" * 70)

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            scaler=scaler,
            tokenizer=tokenizer,
            epoch=epoch
        )

        val_loss = validate(
            model=model,
            loader=validation_loader,
            criterion=criterion,
            tokenizer=tokenizer
        )

        elapsed = time.time() - start_time

        print("\nEpoch results:")
        print(f"Train Loss: {train_loss:.6f}")
        print(f"Validation Loss: {val_loss:.6f}")
        print(f"Time: {elapsed / 60:.2f} minutes")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "time_seconds": elapsed
        })

        # Save training history.
        with open(
            history_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                history,
                f,
                indent=4,
                ensure_ascii=False
            )

        # ----------------------------------------------------
        # Save best checkpoint
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "vocab_size": vocab_size,
                    "pad_id": tokenizer.pad_id,
                    "config": {
                        "d_model": D_MODEL,
                        "n_heads": N_HEADS,
                        "max_steps": MAX_STEPS,
                        "dropout": DROPOUT
                    }
                },
                best_checkpoint
            )

            print(
                "Saved best checkpoint:",
                best_checkpoint
            )

        else:

            epochs_without_improvement += 1

            print(
                "No improvement:",
                epochs_without_improvement,
                "/",
                PATIENCE
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)

    print("Best validation loss:", best_val_loss)
    print("Best checkpoint:", best_checkpoint)
    print("History:", history_path)


if __name__ == "__main__":
    main()
