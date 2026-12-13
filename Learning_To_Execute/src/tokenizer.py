
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

PAD = "<PAD>"
BOS = "<BOS>"
EOS = "<EOS>"
UNK = "<UNK>"

SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]


class CharTokenizer:

    def __init__(self, vocab):
        self.vocab = vocab
        self.id_to_token = {
            idx: token
            for token, idx in vocab.items()
        }

        self.pad_id = vocab[PAD]
        self.bos_id = vocab[BOS]
        self.eos_id = vocab[EOS]
        self.unk_id = vocab[UNK]

    def encode(self, text):
        return [
            self.vocab.get(char, self.unk_id)
            for char in text
        ]

    def decode(self, ids):
        result = []

        for idx in ids:
            token = self.id_to_token.get(idx, UNK)

            if token in (PAD, BOS, EOS):
                continue

            result.append(token)

        return "".join(result)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                self.vocab,
                f,
                ensure_ascii=False,
                indent=4
            )

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            vocab = json.load(f)

        return cls(vocab)


def build_tokenizer():
    chars = set()

    train_path = DATA_DIR / "train.jsonl"

    with open(train_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)

            chars.update(row["model_input"])
            chars.update(row["target_text"])

    vocab = {
        token: idx
        for idx, token in enumerate(SPECIAL_TOKENS)
    }

    for char in sorted(chars):
        vocab[char] = len(vocab)

    tokenizer = CharTokenizer(vocab)

    tokenizer.save(DATA_DIR / "vocab.json")

    print("Vocabulary size:", len(vocab))
    print("Special tokens:", SPECIAL_TOKENS)
    print("Character count:", len(chars))

    return tokenizer


if __name__ == "__main__":
    build_tokenizer()
