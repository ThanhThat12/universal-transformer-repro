
import torch
import torch.nn as nn

from models.transformer import TransformerSeq2Seq


def main():
    print("=" * 65)
    print("TEST TRANSFORMER ENCODER-DECODER")
    print("=" * 65)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Giống cấu hình dataset hiện tại
    vocab_size = 43
    pad_id = 0

    batch_size = 4
    src_len = 20
    tgt_len = 15

    model = TransformerSeq2Seq(
        vocab_size=vocab_size,
        pad_id=pad_id,
        d_model=128,
        n_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=512,
        dropout=0.1
    ).to(device)

    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", f"{total_params:,}")

    src_ids = torch.randint(
        1, vocab_size,
        (batch_size, src_len),
        device=device
    )

    decoder_input = torch.randint(
        1, vocab_size,
        (batch_size, tgt_len),
        device=device
    )

    labels = torch.randint(
        1, vocab_size,
        (batch_size, tgt_len),
        device=device
    )

    # Test forward
    model.eval()

    with torch.no_grad():
        logits = model(src_ids, decoder_input)

    print("Source shape:", src_ids.shape)
    print("Decoder input shape:", decoder_input.shape)
    print("Output shape:", logits.shape)

    assert logits.shape == (
        batch_size,
        tgt_len,
        vocab_size
    )

    print("Forward test: PASS")

    # Test loss
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    loss = criterion(
        logits.reshape(-1, vocab_size),
        labels.reshape(-1)
    )

    print("Initial loss:", loss.item())

    # Test backward
    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    optimizer.zero_grad()

    logits = model(src_ids, decoder_input)

    loss = criterion(
        logits.reshape(-1, vocab_size),
        labels.reshape(-1)
    )

    loss.backward()

    print("Backward test: PASS")

    # Test optimizer
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()

    print("Optimizer test: PASS")

    print("=" * 65)
    print("ALL TESTS COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
