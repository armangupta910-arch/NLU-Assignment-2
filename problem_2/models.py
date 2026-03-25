import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════
# MODEL 1 — Vanilla RNN
# ══════════════════════════════════════════════════════════════
class VanillaRNN(nn.Module):
    """
    Architecture:
      Embedding → single/multi-layer RNN → Linear (vocab projection)

    Hyperparameters (defaults):
      embed_size = 64, hidden_size = 128, num_layers = 2,
      dropout = 0.3, learning_rate = 0.001
    """
    def __init__(self, vocab_size: int, embed_size: int = 64,
                 hidden_size: int = 128, num_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.RNN(
            embed_size, hidden_size, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        emb    = self.dropout(self.embedding(x))          # [B, T, E]
        out, h = self.rnn(emb, hidden)                    # [B, T, H]
        logits = self.fc(self.dropout(out))               # [B, T, V]
        return logits, h

    @torch.no_grad()
    def generate(self, char2idx, idx2char, device,
                 max_len: int = 25, temperature: float = 0.8) -> str:
        self.eval()
        token = torch.tensor([[char2idx['<']]], device=device)
        hidden, result = None, []
        for _ in range(max_len):
            logits, hidden = self.forward(token, hidden)
            logits = logits[:, -1, :] / temperature
            probs  = F.softmax(logits, dim=-1)
            idx    = torch.multinomial(probs, 1).item()
            ch     = idx2char[idx]
            if ch == '>':
                break
            if ch not in ('<', '~'):
                result.append(ch)
            token = torch.tensor([[idx]], device=device)
        return ''.join(result).capitalize()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════
# MODEL 2 — Bidirectional LSTM (BLSTM)
# ══════════════════════════════════════════════════════════════
class BidirectionalLSTM(nn.Module):
    """
    Architecture:
      Embedding → Bidirectional LSTM (concat fwd+bwd) → Linear (vocab)

    Note on generation: BLSTM is non-causal; at inference we run
    the full BLSTM one token at a time, so the backward direction
    sees only the current token at each step (no future context).
    This is a known limitation — noted in the qualitative analysis.

    Hyperparameters (defaults):
      embed_size = 64, hidden_size = 128, num_layers = 2,
      dropout = 0.3, learning_rate = 0.001
    """
    def __init__(self, vocab_size: int, embed_size: int = 64,
                 hidden_size: int = 128, num_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(
            embed_size, hidden_size, num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size * 2, vocab_size)  # 2× for bidir

    def forward(self, x, hidden=None):
        emb        = self.dropout(self.embedding(x))     # [B, T, E]
        out, h     = self.lstm(emb, hidden)              # [B, T, 2H]
        logits     = self.fc(self.dropout(out))          # [B, T, V]
        return logits, h

    @torch.no_grad()
    def generate(self, char2idx, idx2char, device,
             max_len: int = 25, temperature: float = 0.8) -> str:
        self.eval()
        token = torch.tensor([[char2idx['<']]], device=device)
        hidden, result = None, []

        for _ in range(max_len):
            logits, hidden = self.forward(token, hidden)

            # ── Fix: strip backward hidden states after each step ──────────
            h, c = hidden
            # h, c shape: [num_layers*2, B, H]
            # Forward layers are at even indices: 0, 2, 4, ...
            # Backward layers are at odd indices:  1, 3, 5, ...
            h_fwd = h[0::2].contiguous()   # [num_layers, B, H]
            c_fwd = c[0::2].contiguous()   # [num_layers, B, H]

            # Rebuild full tensor — zero out the backward layers.
            # We must restore original shape [num_layers*2, B, H]
            # because self.lstm still expects bidirectional hidden state.
            full_h = torch.zeros_like(h)
            full_c = torch.zeros_like(c)
            full_h[0::2] = h_fwd   # put forward states back at even indices
            full_c[0::2] = c_fwd   # backward indices (odd) stay zero
            hidden = (full_h, full_c)
            # ───────────────────────────────────────────────────────────────

            logits = logits[:, -1, :] / temperature
            probs  = F.softmax(logits, dim=-1)
            idx    = torch.multinomial(probs, 1).item()
            ch     = idx2char[idx]
            if ch == '>':
                break
            if ch not in ('<', '~'):
                result.append(ch)
            token = torch.tensor([[idx]], device=device)

        return ''.join(result).capitalize()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════
# MODEL 3 — RNN with Basic Attention
# ══════════════════════════════════════════════════════════════
class RNNWithAttention(nn.Module):
    """
    Architecture:
      Embedding → GRU → Scaled-dot-product self-attention over past
      hidden states → combine(concat) → Linear (vocab)

    At each time-step t the attention query is the current hidden
    state and the keys/values are all previous hidden states.
    The context vector is concatenated with the current output
    and projected back to hidden_size before the final linear.

    Hyperparameters (defaults):
      embed_size = 64, hidden_size = 128, num_layers = 2,
      dropout = 0.3, learning_rate = 0.001
    """
    def __init__(self, vocab_size: int, embed_size: int = 64,
                 hidden_size: int = 128, num_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.embedding  = nn.Embedding(vocab_size, embed_size)
        self.gru = nn.GRU(
            embed_size, hidden_size, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)

        # Attention projections
        self.attn_query   = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attn_key     = nn.Linear(hidden_size, hidden_size, bias=False)
        # Combine current output + context
        self.attn_combine = nn.Linear(hidden_size * 2, hidden_size)
        self.fc           = nn.Linear(hidden_size, vocab_size)

    def _attend(self, query, keys):
        """
        query : [B, 1, H]
        keys  : [B, T, H]   (past hidden states)
        returns context [B, 1, H] and weights [B, 1, T]
        """
        Q = self.attn_query(query)                  # [B, 1, H]
        K = self.attn_key(keys)                     # [B, T, H]
        scale   = self.hidden_size ** 0.5
        scores  = torch.bmm(Q, K.transpose(1, 2)) / scale   # [B, 1, T]
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights, keys)          # [B, 1, H]
        return context, weights

    def forward(self, x, hidden=None):
        emb       = self.dropout(self.embedding(x))     # [B, T, E]
        rnn_out, h = self.gru(emb, hidden)              # [B, T, H]

        # Step-wise attention (causal: at t only attend to 0..t-1)
        combined_list = []
        for t in range(rnn_out.size(1)):
            curr = rnn_out[:, t:t+1, :]              # [B, 1, H]
            if t == 0:
                context = curr                       # no past yet
            else:
                past = rnn_out[:, :t, :]             # [B, t, H]
                context, _ = self._attend(curr, past)
            merged = torch.cat([curr, context], dim=-1)   # [B, 1, 2H]
            merged = F.relu(self.attn_combine(merged))    # [B, 1, H]
            combined_list.append(merged)

        output = torch.cat(combined_list, dim=1)     # [B, T, H]
        logits = self.fc(self.dropout(output))       # [B, T, V]
        return logits, h

    @torch.no_grad()
    def generate(self, char2idx, idx2char, device,
                 max_len: int = 25, temperature: float = 0.8) -> str:
        self.eval()
        token  = torch.tensor([[char2idx['<']]], device=device)
        hidden = None
        result = []
        history: list[torch.Tensor] = []   # past rnn hidden states [1,1,H]

        for _ in range(max_len):
            emb       = self.dropout(self.embedding(token))  # [1,1,E]
            curr, hidden = self.gru(emb, hidden)             # [1,1,H]
            history.append(curr)

            if len(history) == 1:
                context = curr
            else:
                past    = torch.cat(history[:-1], dim=1)    # [1, t, H]
                context, _ = self._attend(curr, past)

            merged = torch.cat([curr, context], dim=-1)
            merged = F.relu(self.attn_combine(merged))
            logits = self.fc(self.dropout(merged[:, -1, :])) / temperature
            probs  = F.softmax(logits, dim=-1)
            idx    = torch.multinomial(probs, 1).item()
            ch     = idx2char[idx]
            if ch == '>':
                break
            if ch not in ('<', '~'):
                result.append(ch)
            token = torch.tensor([[idx]], device=device)

        return ''.join(result).capitalize()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)