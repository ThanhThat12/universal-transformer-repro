
import torch
import torch.nn as nn

from models.lstm import LSTMSeq2Seq


def main():
    print("=" * 60)
    print("TEST LSTM ENCODER-DECODER WITH BAHdanAU ATTENTION")
    print("=" * 60)

    # Configuration
    vocab_size = 43
    pad_id = 0
    batch_size = 4
    src_len = 20
    target_len = 15

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Create model
    model = LSTMSeq2Seq(
        vocab_size=vocab_size,
        pad_id=pad_id,
        embedding_dim=128,
        hidden_dim=128,
        num_layers=2,
        dropout=0.1
    ).to(device)

    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", f"{total_params:,}")

    # Dummy inputs
    src_ids = torch.randint(
        1, vocab_size,
        (batch_size, src_len),
        device=device
    )

    decoder_input = torch.randint(
        1, vocab_size,
        (batch_size, target_len),
        device=device
    )

    labels = torch.randint(
        1, vocab_size,
        (batch_size, target_len),
        device=device
    )

    # Forward test
    model.train()

    logits = model(src_ids, decoder_input)

    print("Source shape:", src_ids.shape)
    print("Decoder input shape:", decoder_input.shape)
    print("Output shape:", logits.shape)

    assert logits.shape == (
        batch_size,
        target_len,
        vocab_size
    )

    # Loss test
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    loss = criterion(
        logits.reshape(-1, vocab_size),
        labels.reshape(-1)
    )

    print("Initial loss:", loss.item())

    # Backward test
    loss.backward()

    has_gradient = any(
        p.grad is not None
        for p in model.parameters()
        if p.requires_grad
    )

    assert has_gradient

    print("Backward test: PASS")

    # Optimizer test
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    optimizer.step()

    print("Optimizer test: PASS")
    print("Forward test: PASS")
    print("All tests completed successfully.")


if __name__ == "__main__":
    main()
