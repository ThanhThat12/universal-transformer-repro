
import torch
import torch.nn as nn

from pathlib import Path

from tokenizer import CharTokenizer
from dataset import create_dataloader
from src.models.universal_transformer import UniversalTransformer


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def main():

    print("=" * 60)
    print("UNIVERSAL TRANSFORMER - MODEL TEST")
    print("=" * 60)

    print("Device:", DEVICE)

    # 1. Load tokenizer
    tokenizer = CharTokenizer.load(
        DATA_DIR / "vocab.json"
    )

    vocab_size = len(tokenizer.vocab)

    print("Vocabulary size:", vocab_size)

    # 2. Load một batch nhỏ để kiểm tra
    loader = create_dataloader(
        split="train",
        tokenizer=tokenizer,
        batch_size=4,
        shuffle=False
    )

    batch = next(iter(loader))

    src_ids = batch["src_ids"].to(DEVICE)
    decoder_input = batch["decoder_input"].to(DEVICE)
    labels = batch["labels"].to(DEVICE)

    print("\nInput shapes:")
    print("Source:", src_ids.shape)
    print("Decoder:", decoder_input.shape)
    print("Labels:", labels.shape)

    # 3. Initialize Universal Transformer
    model = UniversalTransformer(
        vocab_size=vocab_size,
        pad_id=tokenizer.pad_id,
        d_model=128,
        n_heads=4,
        max_steps=8,
        dropout=0.1
    ).to(DEVICE)

    total_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\nModel configuration:")
    print("d_model: 128")
    print("Attention heads: 4")
    print("Recurrent steps: 8")
    print("Trainable parameters:", f"{total_params:,}")

    # 4. Forward pass
    model.train()

    logits = model(
        src_ids,
        decoder_input
    )

    print("\nOutput shape:", logits.shape)

    assert logits.shape[0] == labels.shape[0]
    assert logits.shape[1] == labels.shape[1]
    assert logits.shape[2] == vocab_size

    # 5. Calculate loss
    criterion = nn.CrossEntropyLoss(
        ignore_index=tokenizer.pad_id
    )

    loss = criterion(
        logits.reshape(-1, vocab_size),
        labels.reshape(-1)
    )

    print("Initial loss:", loss.item())

    assert torch.isfinite(loss)

    # 6. Backpropagation
    model.zero_grad()

    loss.backward()

    grad_count = sum(
        1 for p in model.parameters()
        if p.grad is not None
    )

    print("Parameters receiving gradients:", grad_count)

    assert grad_count > 0

    # 7. Check shared recurrent blocks
    print("\nShared parameter check:")

    print(
        "Encoder block object:",
        id(model.encoder_block)
    )

    print(
        "Decoder block object:",
        id(model.decoder_block)
    )

    print("\nALL MODEL TESTS PASSED!")


if __name__ == "__main__":
    main()
