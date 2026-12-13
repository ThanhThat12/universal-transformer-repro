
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
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class FeedForward(nn.Module):
    def __init__(
        self,
        d_model,
        dim_feedforward=512,
        dropout=0.1,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.network(x)


class UTEncoderBlock(nn.Module):
    def __init__(
        self,
        d_model,
        n_heads,
        dim_feedforward=512,
        dropout=0.1,
    ):
        super().__init__()

        self.self_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.feed_forward = FeedForward(
            d_model=d_model,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, src_padding_mask=None):
        attention_output, _ = self.self_attention(
            query=x,
            key=x,
            value=x,
            key_padding_mask=src_padding_mask,
            need_weights=False,
        )

        x = self.norm1(
            x + self.dropout1(attention_output)
        )

        ff_output = self.feed_forward(x)

        x = self.norm2(
            x + self.dropout2(ff_output)
        )

        return x


class UTDecoderBlock(nn.Module):
    def __init__(
        self,
        d_model,
        n_heads,
        dim_feedforward=512,
        dropout=0.1,
    ):
        super().__init__()

        self.self_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.feed_forward = FeedForward(
            d_model=d_model,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        x,
        memory,
        causal_mask=None,
        tgt_padding_mask=None,
        memory_padding_mask=None,
    ):
        self_attention_output, _ = self.self_attention(
            query=x,
            key=x,
            value=x,
            attn_mask=causal_mask,
            key_padding_mask=tgt_padding_mask,
            need_weights=False,
        )

        x = self.norm1(
            x + self.dropout1(self_attention_output)
        )

        cross_attention_output, _ = self.cross_attention(
            query=x,
            key=memory,
            value=memory,
            key_padding_mask=memory_padding_mask,
            need_weights=False,
        )

        x = self.norm2(
            x + self.dropout2(cross_attention_output)
        )

        ff_output = self.feed_forward(x)

        x = self.norm3(
            x + self.dropout3(ff_output)
        )

        return x


class UniversalTransformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        pad_id=0,
        d_model=128,
        n_heads=4,
        max_steps=8,
        dropout=0.1,
        dim_feedforward=512,
        max_len=2048,
        num_tasks=6,
    ):
        super().__init__()

        self.pad_id = pad_id
        self.d_model = d_model
        self.max_steps = max_steps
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

        self.position_encoding = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=max_len,
            dropout=dropout,
        )

        # Embedding biểu diễn bước lặp của Universal Transformer.
        self.encoder_step_embedding = nn.Embedding(
            max_steps,
            d_model,
        )

        self.decoder_step_embedding = nn.Embedding(
            max_steps,
            d_model,
        )

        # Encoder block được chia sẻ trọng số qua tất cả các bước.
        self.encoder_block = UTEncoderBlock(
            d_model=d_model,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        # Decoder block cũng được chia sẻ trọng số.
        self.decoder_block = UTDecoderBlock(
            d_model=d_model,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        self.output_projection = nn.Linear(
            d_model,
            vocab_size,
        )

        self.embedding_scale = math.sqrt(d_model)

    @staticmethod
    def generate_causal_mask(length, device):
        return torch.triu(
            torch.ones(
                length,
                length,
                dtype=torch.bool,
                device=device,
            ),
            diagonal=1,
        )

    def encode(self, src_ids, task_vectors=None):
        """
        src_ids: [B, S]
        task_vectors: [B, D]
        """

        src_padding_mask = src_ids.eq(self.pad_id)

        x = self.embedding(src_ids) * self.embedding_scale

        if task_vectors is not None:
            x = x + task_vectors.unsqueeze(1)

        x = self.position_encoding(x)

        for step in range(self.max_steps):
            step_ids = torch.full(
                (1,),
                step,
                dtype=torch.long,
                device=src_ids.device,
            )

            step_embedding = self.encoder_step_embedding(
                step_ids
            ).unsqueeze(1)

            x = x + step_embedding

            x = self.encoder_block(
                x,
                src_padding_mask=src_padding_mask,
            )

        return x, src_padding_mask

    def decode(
        self,
        decoder_input,
        memory,
        memory_padding_mask=None,
        task_vectors=None,
    ):
        """
        decoder_input: [B, T]
        memory: [B, S, D]
        """

        tgt_padding_mask = decoder_input.eq(self.pad_id)

        x = self.embedding(decoder_input) * self.embedding_scale

        if task_vectors is not None:
            x = x + task_vectors.unsqueeze(1)

        x = self.position_encoding(x)

        causal_mask = self.generate_causal_mask(
            decoder_input.size(1),
            decoder_input.device,
        )

        for step in range(self.max_steps):
            step_ids = torch.full(
                (1,),
                step,
                dtype=torch.long,
                device=decoder_input.device,
            )

            step_embedding = self.decoder_step_embedding(
                step_ids
            ).unsqueeze(1)

            x = x + step_embedding

            x = self.decoder_block(
                x=x,
                memory=memory,
                causal_mask=causal_mask,
                tgt_padding_mask=tgt_padding_mask,
                memory_padding_mask=memory_padding_mask,
            )

        return x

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

        task_vectors = self.task_embedding(task_ids)

        memory, memory_padding_mask = self.encode(
            src_ids,
            task_vectors=task_vectors,
        )

        decoder_output = self.decode(
            decoder_input=decoder_input,
            memory=memory,
            memory_padding_mask=memory_padding_mask,
            task_vectors=task_vectors,
        )

        logits = self.output_projection(decoder_output)

        return logits
