
import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2048, dropout=0.1):
        super().__init__()

        self.dropout = nn.Dropout(dropout)

        position = torch.arange(
            max_len,
            dtype=torch.float,
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(
                position * div_term
            )
        else:
            pe[:, 1::2] = torch.cos(
                position * div_term[:-1]
            )

        self.register_buffer(
            "pe",
            pe.unsqueeze(0),
        )

    def forward(self, x):
        """
        x: [B, L, D]
        """

        x = x + self.pe[:, :x.size(1), :]

        return self.dropout(x)


class TransformerSeq2Seq(nn.Module):
    def __init__(
        self,
        vocab_size,
        pad_id=0,
        d_model=128,
        n_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=512,
        dropout=0.1,
        max_len=2048,
        num_tasks=6,
    ):
        super().__init__()

        self.pad_id = pad_id
        self.d_model = d_model
        self.num_tasks = num_tasks

        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=pad_id,
        )

        self.task_embedding = nn.Embedding(
            num_tasks,
            d_model,
        )

        self.positional_encoding = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=max_len,
            dropout=dropout,
        )

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=n_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=False,
        )

        self.output_projection = nn.Linear(
            d_model,
            vocab_size,
        )

        self.embedding_scale = math.sqrt(d_model)

    @staticmethod
    def generate_causal_mask(length, device):
        """
        True tại các vị trí decoder không được phép nhìn thấy.
        """

        return torch.triu(
            torch.ones(
                length,
                length,
                dtype=torch.bool,
                device=device,
            ),
            diagonal=1,
        )

    def forward(self, src_ids, decoder_input, task_ids=None):
        """
        src_ids:       [B, S]
        decoder_input: [B, T]
        task_ids:      [B]

        Return:
            logits: [B, T, vocab_size]
        """

        batch_size = src_ids.size(0)

        if task_ids is None:
            task_ids = torch.zeros(
                batch_size,
                dtype=torch.long,
                device=src_ids.device,
            )

        task_ids = task_ids.to(
            device=src_ids.device,
            dtype=torch.long,
        )

        task_vectors = self.task_embedding(task_ids).unsqueeze(1)

        src_padding_mask = src_ids.eq(self.pad_id)
        tgt_padding_mask = decoder_input.eq(self.pad_id)

        src_emb = self.embedding(src_ids)
        tgt_emb = self.embedding(decoder_input)

        src_emb = src_emb * self.embedding_scale
        tgt_emb = tgt_emb * self.embedding_scale

        # Điều kiện hóa Encoder và Decoder theo task.
        src_emb = src_emb + task_vectors
        tgt_emb = tgt_emb + task_vectors

        src_emb = self.positional_encoding(src_emb)
        tgt_emb = self.positional_encoding(tgt_emb)

        causal_mask = self.generate_causal_mask(
            decoder_input.size(1),
            decoder_input.device,
        )

        transformer_output = self.transformer(
            src=src_emb,
            tgt=tgt_emb,
            tgt_mask=causal_mask,
            src_key_padding_mask=src_padding_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask,
        )

        logits = self.output_projection(transformer_output)

        return logits
