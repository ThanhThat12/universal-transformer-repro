
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class LSTMEncoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        pad_id=0,
        embedding_dim=128,
        hidden_dim=128,
        num_layers=2,
        dropout=0.1,
    ):
        super().__init__()

        self.pad_id = pad_id
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_id,
        )

        self.dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, src_ids, task_embedding=None):
        """
        src_ids: [B, S]
        task_embedding: [B, E]
        """

        lengths = src_ids.ne(self.pad_id).sum(dim=1)
        lengths = lengths.clamp(min=1)

        embedded = self.embedding(src_ids)

        if task_embedding is not None:
            embedded = embedded + task_embedding.unsqueeze(1)

        embedded = self.dropout(embedded)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        packed_outputs, (hidden, cell) = self.lstm(packed)

        outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=src_ids.size(1),
        )

        return outputs, (hidden, cell)


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()

        self.encoder_projection = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False,
        )

        self.decoder_projection = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False,
        )

        self.energy_projection = nn.Linear(
            hidden_dim,
            1,
            bias=False,
        )

    def forward(self, decoder_hidden, encoder_outputs, src_padding_mask=None):
        """
        decoder_hidden: [B, H]
        encoder_outputs: [B, S, H]
        src_padding_mask: [B, S], True tại vị trí PAD
        """

        encoder_features = self.encoder_projection(encoder_outputs)

        decoder_features = self.decoder_projection(
            decoder_hidden
        ).unsqueeze(1)

        energy = self.energy_projection(
            torch.tanh(encoder_features + decoder_features)
        ).squeeze(-1)

        if src_padding_mask is not None:
            energy = energy.masked_fill(
                src_padding_mask,
                torch.finfo(energy.dtype).min,
            )

        attention_weights = torch.softmax(energy, dim=-1)

        context = torch.bmm(
            attention_weights.unsqueeze(1),
            encoder_outputs,
        ).squeeze(1)

        return context, attention_weights


class LSTMDecoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        pad_id=0,
        embedding_dim=128,
        hidden_dim=128,
        num_layers=2,
        dropout=0.1,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_id,
        )

        self.attention = BahdanauAttention(hidden_dim)

        self.dropout = nn.Dropout(dropout)

        self.cells = nn.ModuleList([
            nn.LSTMCell(
                embedding_dim + hidden_dim if layer == 0 else hidden_dim,
                hidden_dim,
            )
            for layer in range(num_layers)
        ])

        self.output_projection = nn.Linear(
            hidden_dim * 2,
            vocab_size,
        )

        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

    def forward(
        self,
        decoder_input,
        encoder_outputs,
        encoder_state,
        src_padding_mask=None,
        task_embedding=None,
    ):
        """
        decoder_input: [B, T]
        encoder_outputs: [B, S, H]
        encoder_state: (hidden, cell)
        task_embedding: [B, E]
        """

        batch_size, target_length = decoder_input.shape

        hidden, cell = encoder_state

        hidden_states = [
            hidden[layer] for layer in range(self.num_layers)
        ]

        cell_states = [
            cell[layer] for layer in range(self.num_layers)
        ]

        outputs = []

        for t in range(target_length):
            token_ids = decoder_input[:, t]

            token_embedding = self.embedding(token_ids)

            if task_embedding is not None:
                token_embedding = token_embedding + task_embedding

            token_embedding = self.dropout(token_embedding)

            context, _ = self.attention(
                hidden_states[-1],
                encoder_outputs,
                src_padding_mask,
            )

            layer_input = torch.cat(
                [token_embedding, context],
                dim=-1,
            )

            for layer, lstm_cell in enumerate(self.cells):
                h, c = lstm_cell(
                    layer_input,
                    (hidden_states[layer], cell_states[layer]),
                )

                hidden_states[layer] = h
                cell_states[layer] = c

                layer_input = self.dropout(h)

            final_hidden = hidden_states[-1]

            context, _ = self.attention(
                final_hidden,
                encoder_outputs,
                src_padding_mask,
            )

            combined = torch.cat(
                [final_hidden, context],
                dim=-1,
            )

            logits = self.output_projection(combined)

            outputs.append(logits)

        if not outputs:
            return decoder_input.new_zeros(
                batch_size,
                0,
                self.output_projection.out_features,
                dtype=torch.float,
            )

        return torch.stack(outputs, dim=1)


class LSTMSeq2Seq(nn.Module):
    def __init__(
        self,
        vocab_size,
        pad_id=0,
        embedding_dim=128,
        hidden_dim=128,
        num_layers=2,
        dropout=0.1,
        num_tasks=6,
    ):
        super().__init__()

        self.pad_id = pad_id
        self.num_tasks = num_tasks
        self.embedding_dim = embedding_dim

        self.task_embedding = nn.Embedding(
            num_tasks,
            embedding_dim,
        )

        self.encoder = LSTMEncoder(
            vocab_size=vocab_size,
            pad_id=pad_id,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

        self.decoder = LSTMDecoder(
            vocab_size=vocab_size,
            pad_id=pad_id,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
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

        task_vectors = self.task_embedding(task_ids)

        encoder_outputs, encoder_state = self.encoder(
            src_ids,
            task_vectors,
        )

        src_padding_mask = src_ids.eq(self.pad_id)

        logits = self.decoder(
            decoder_input=decoder_input,
            encoder_outputs=encoder_outputs,
            encoder_state=encoder_state,
            src_padding_mask=src_padding_mask,
            task_embedding=task_vectors,
        )

        return logits
