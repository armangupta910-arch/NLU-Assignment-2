# train.py

import torch
import torch.nn as nn
import torch.optim as optim
from data_utils import load_names, build_vocab, get_dataloader
from models import VanillaRNN, BidirectionalLSTM, RNNWithAttention

# ── Config ───────────────────────────────────────────────────
FILEPATH     = 'TrainingNames.txt'
BATCH_SIZE   = 64
MAX_LEN      = 30
EMBED_SIZE   = 64
HIDDEN_SIZE  = 128
NUM_LAYERS   = 2
DROPOUT      = 0.3
LR           = 0.001
EPOCHS       = 150
DEVICE       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Data ─────────────────────────────────────────────────────
names           = load_names(FILEPATH)
char2idx, idx2char = build_vocab(names)
VOCAB_SIZE      = len(char2idx)
loader          = get_dataloader(names, char2idx, BATCH_SIZE, MAX_LEN)

print(f"Total names : {len(names)}")
print(f"Vocab size  : {VOCAB_SIZE}")
print(f"Device      : {DEVICE}")

# ── Training helper ──────────────────────────────────────────
def train_model(model, loader, epochs, lr, model_name):
    model.to(DEVICE)
    optimizer  = optim.Adam(model.parameters(), lr=lr)
    scheduler  = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    criterion  = nn.CrossEntropyLoss(ignore_index=char2idx['~'])

    print(f"\n{'='*55}")
    print(f" Training: {model_name}")
    print(f" Parameters: {model.count_parameters():,}")
    print(f"{'='*55}")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits, _ = model(x)           # [B, T, V]
            B, T, V   = logits.shape
            loss      = criterion(logits.reshape(B * T, V), y.reshape(B * T))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        avg = total_loss / len(loader)
        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d}/{epochs}  Loss: {avg:.4f}")

    torch.save(model.state_dict(), f'{model_name}.pt')
    print(f"  Saved → {model_name}.pt")
    return model


# ── Instantiate & train all three ────────────────────────────
rnn_model   = VanillaRNN(VOCAB_SIZE, EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT)
blstm_model = BidirectionalLSTM(VOCAB_SIZE, EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT)
attn_model  = RNNWithAttention(VOCAB_SIZE, EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT)

rnn_model   = train_model(rnn_model,   loader, EPOCHS, LR, 'VanillaRNN')
blstm_model = train_model(blstm_model, loader, EPOCHS, LR, 'BLSTM')
attn_model  = train_model(attn_model,  loader, EPOCHS, LR, 'RNNAttention')