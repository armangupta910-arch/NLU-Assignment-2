import torch
from torch.utils.data import Dataset, DataLoader

# ── Special tokens ──────────────────────────────────────────
PAD_TOKEN = '~'
SOS_TOKEN = '<'   # start-of-sequence
EOS_TOKEN = '>'   # end-of-sequence


def load_names(filepath: str) -> list[str]:
    """Load and clean names from file."""
    names = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Keep only alphabetic chars and spaces; lower-case
            cleaned = ''.join(c for c in line if c.isalpha() or c == ' ')
            cleaned = ' '.join(cleaned.split())   # collapse whitespace
            cleaned = cleaned.strip().lower()
            if len(cleaned) > 1:
                names.append(cleaned)
    return names


def build_vocab(names: list[str]):
    """Build character-level vocabulary."""
    chars = sorted(set(''.join(names)))
    all_tokens = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN] + chars
    char2idx = {c: i for i, c in enumerate(all_tokens)}
    idx2char = {i: c for c, i in char2idx.items()}
    return char2idx, idx2char


def encode_name(name: str, char2idx: dict, max_len: int = 30) -> list[int]:
    """Encode a name as a list of token indices (with SOS/EOS)."""
    seq = [char2idx[SOS_TOKEN]]
    for c in name:
        if c in char2idx:
            seq.append(char2idx[c])
    seq.append(char2idx[EOS_TOKEN])
    # Pad / truncate
    seq = seq[:max_len]
    seq += [char2idx[PAD_TOKEN]] * (max_len - len(seq))
    return seq


class NameDataset(Dataset):
    def __init__(self, names: list[str], char2idx: dict, max_len: int = 30):
        self.char2idx = char2idx
        self.data = [encode_name(n, char2idx, max_len) for n in names]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq = torch.tensor(self.data[idx], dtype=torch.long)
        # Input: all but last token | Target: all but first token
        return seq[:-1], seq[1:]


def get_dataloader(names, char2idx, batch_size=64, max_len=30, shuffle=True):
    ds = NameDataset(names, char2idx, max_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)