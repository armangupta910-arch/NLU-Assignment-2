# evaluate.py

from data_utils import load_names, build_vocab


def novelty_rate(generated: list[str], training: list[str]) -> float:
    """% of generated names NOT in the training set."""
    def normalize(name):
        return name.strip().lower()

    train_set = set(normalize(n) for n in training)
    novel = sum(1 for n in generated if normalize(n) not in train_set)
    return novel / len(generated) * 100 if generated else 0.0


def diversity_score(generated: list[str]) -> float:
    """Unique names / total generated names."""
    return len(set(generated)) / len(generated) * 100 if generated else 0.0


def avg_length(generated: list[str]) -> float:
    return sum(len(n) for n in generated) / len(generated) if generated else 0.0


def evaluate(label: str, generated: list[str], training: list[str]):
    nr  = novelty_rate(generated, training)
    div = diversity_score(generated)
    avg = avg_length(generated)
    print(f"\n{'─'*45}")
    print(f" Model         : {label}")
    print(f" Generated     : {len(generated)}")
    print(f" Novelty Rate  : {nr:.2f}%")
    print(f" Diversity     : {div:.2f}%")
    print(f" Avg Length    : {avg:.2f} chars")
    print(f"{'─'*45}")
    return {'model': label, 'novelty': nr, 'diversity': div, 'avg_len': avg}


# ── Load names ───────────────────────────────────────────────
training_names = load_names('TrainingNames.txt')


def load_generated(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


rnn_names   = load_generated('generated_rnn.txt')
blstm_names = load_generated('generated_blstm.txt')
attn_names  = load_generated('generated_attn.txt')

results = []
results.append(evaluate('Vanilla RNN',   rnn_names,   training_names))
results.append(evaluate('BLSTM',         blstm_names, training_names))
results.append(evaluate('RNN+Attention', attn_names,  training_names))

# ── Summary table ────────────────────────────────────────────
print("\n\n{'='*55}")
print(f"{'Model':<20} {'Novelty':>10} {'Diversity':>12} {'Avg Len':>10}")
print('─'*55)
for r in results:
    print(f"{r['model']:<20} {r['novelty']:>9.2f}%  {r['diversity']:>10.2f}%  {r['avg_len']:>8.2f}")