import re
import collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random
from wordcloud import WordCloud
import math
import random
import matplotlib.patches as mpatches
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


"""
Task 1: Dataset Preparation
"""
random.seed(42)
np.random.seed(42)

# ─── Load raw text ────────────────────────────────────────────────────────────

with open("dataset_p1/corpus.txt", "r", encoding="utf-8", errors="ignore") as f:
    raw_text = f.read()

# ─── Split into logical documents ────────────────────────────────────────────
# The dataset is scraped from multiple web pages; each page ends with a
# "X/Y" page marker followed by a timestamp. We use the timestamp pattern
# as a natural document boundary.

raw_docs = re.split(r'\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*[AP]M\s*[^\n]*\n', raw_text)
documents_raw = [d.strip() for d in raw_docs if len(d.strip()) > 100]
print(f"[INFO] Raw document chunks found: {len(documents_raw)}")

# ─── Stopword list ────────────────────────────────────────────────────────────

STOPWORDS = {
    'a','an','the','and','or','but','in','on','at','to','for','of','with',
    'by','from','as','is','was','are','were','be','been','being','have','has',
    'had','do','does','did','will','would','could','should','may','might',
    'shall','can','this','that','these','those','it','its','they','their',
    'them','we','our','us','i','my','me','he','she','his','her','him',
    'you','your','all','any','each','few','more','most','other','some',
    'such','no','not','only','own','same','so','than','too','very','just',
    'about','above','after','also','before','between','during','into',
    'through','under','while','both','if','then','there','when','where',
    'which','who','whom','whose','how','what','per','new','iit','iitj',
    'please','email','updated','last','page','portal','copyright','reserved',
    'links','link','website','web','contact','old','important','www','http',
    'https','ac','dot','at','no','am','pm','nd','rd','th','st','get','set',
    'use','used','using','make','made','take','taken','give','given','see',
    'look','include','including','includes','one','two','three','four','five',
    'six','seven','eight','nine','ten','etc','ii','iii','iv','vi','vii',
    'viii','ix','xi','xii','based','well','first','second','third','also',
    'thus','often','year','years','level','levels','list','like','different',
    'various','following','number','due','across','within','along','need',
    'able','back','even','every','now','however','hence','since','although'
}

# ─── Preprocessing functions ──────────────────────────────────────────────────

def remove_boilerplate(text):
    """Remove URLs, obfuscated emails, phone numbers, timestamps, nav items."""
    text = re.sub(r'\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*[AP]M', ' ', text)
    text = re.sub(r'\b\d{1,3}/\d{1,3}\b', ' ', text)                  # page fractions
    text = re.sub(r'\w+\[at\]\w+\[dot\]\w+(?:\[dot\]\w+)*', ' ', text) # obfuscated emails
    text = re.sub(r'\b0\d{3}\s*\d{3}\s*\d{4}\b', ' ', text)            # phone numbers
    text = re.sub(r'https?://\S+', ' ', text)                           # URLs
    boilerplate = [
        r'Copyright \d+ All Rights Reserved.*',
        r'Digital Infrastructure.*IIT Jodhpur.*',
        r'N\.H\.\s*62.*Rajasthan.*',
        r'For any comments/enquiries.*',
        r'Last Updated.*',
        r'Intranet Links.*',
        r'Important links.*',
        r'NIRF Internal Committee.*',
        r'Correspondence RTI Tenders.*',
        r'Techscape Contact Old Website.*',
        r'NCCR Portal How To Reach.*',
        r'Donations Web Policy.*',
        r'CERT-IN Help.*',
        r'Feedback CERT-IN.*',
        r'Web Information.*',
    ]
    for pattern in boilerplate:
        text = re.sub(pattern, ' ', text, flags=re.IGNORECASE)
    return text

def remove_non_english(text):
    """Remove non-ASCII characters (Devanagari script, special symbols, etc.)."""
    return re.sub(r'[^\x00-\x7F]+', ' ', text)

def preprocess_document(text):
    """Full preprocessing pipeline for a single document."""
    text = remove_boilerplate(text)
    text = remove_non_english(text)
    text = text.lower()                                         # lowercase
    text = re.sub(r'[^a-z0-9\s\-]', ' ', text)                # remove punctuation
    text = re.sub(r'(?<!\w)-|-(?!\w)', ' ', text)              # remove stray hyphens
    text = re.sub(r'\s+', ' ', text).strip()                   # collapse whitespace
    return text

def tokenize(text, min_len=3):
    """Tokenize, keep alphabetic tokens, remove stopwords."""
    tokens = text.split()
    tokens = [t for t in tokens if t.isalpha()]
    tokens = [t for t in tokens if len(t) >= min_len]
    tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens

# ─── Process all documents ───────────────────────────────────────────────────

clean_docs     = []
tokenized_docs = []

for doc in documents_raw:
    clean  = preprocess_document(doc)
    tokens = tokenize(clean)
    if len(tokens) >= 20:
        clean_docs.append(clean)
        tokenized_docs.append(tokens)

all_tokens = [t for doc in tokenized_docs for t in doc]
freq       = collections.Counter(all_tokens)
vocab      = sorted(freq.keys())
vocab_size = len(vocab)

# ─── Print statistics ────────────────────────────────────────────────────────

print(f"\n{'─'*55}")
print("DATASET STATISTICS")
print(f"{'─'*55}")
print(f"  Total documents (after cleaning)  : {len(clean_docs)}")
print(f"  Total tokens                      : {len(all_tokens):,}")
print(f"  Vocabulary size                   : {vocab_size:,}")
print(f"  Avg. tokens per document          : {len(all_tokens)//max(len(clean_docs),1)}")
print(f"\n  Top 25 most frequent words:")
print(f"  {'Word':<28} {'Count':>6}")
print(f"  {'─'*36}")
for word, cnt in freq.most_common(25):
    print(f"  {word:<28} {cnt:>6}")
print(f"{'─'*55}\n")

# Join tokens into a single string
text = " ".join(all_tokens)

# Generate word cloud
wc = WordCloud(
    width=1200,
    height=600,
    background_color='black',
    colormap='plasma',
    max_words=200,
    random_state=42
).generate(text)

# Plot
plt.figure(figsize=(14, 7))
plt.imshow(wc, interpolation='bilinear')
plt.axis('off')

plt.savefig("real_wordcloud.png", dpi=150, bbox_inches='tight')
plt.close()

print("[SAVED] real_wordcloud.png")


"""
Task 2: Word2Vec Training (CBOW & Skip-gram with Negative Sampling)
"""

random.seed(42)
np.random.seed(42)

# ─── Build filtered vocabulary ────────────────────────────────────────────────

MIN_COUNT = 2
freq_filtered = {w: c for w, c in freq.items() if c >= MIN_COUNT}
vocab_list    = sorted(freq_filtered.keys())
word2idx      = {w: i for i, w in enumerate(vocab_list)}
idx2word      = {i: w for w, i in word2idx.items()}
V             = len(vocab_list)
print(f"Filtered vocabulary size (min_count={MIN_COUNT}): {V}")

# Convert tokenized corpus to integer index sequences
corpus = [[word2idx[w] for w in doc if w in word2idx] for doc in tokenized_docs]
corpus = [doc for doc in corpus if len(doc) >= 5]
print(f"Training documents after filtering: {len(corpus)}")

# ─── Negative sampling table (unigram^0.75 distribution) ──────────────────────

def build_neg_table(freq_filtered, vocab_list, table_size=1_000_000):
    counts  = np.array([freq_filtered[w] ** 0.75 for w in vocab_list])
    counts /= counts.sum()
    table   = np.zeros(table_size, dtype=np.int32)
    cumul   = np.cumsum(counts)
    j = 0
    for i in range(table_size):
        while j < len(cumul) - 1 and i / table_size > cumul[j]:
            j += 1
        table[i] = j
    return table

neg_table = build_neg_table(freq_filtered, vocab_list)

def get_negatives(target_idx, num_neg):
    negs = []
    while len(negs) < num_neg:
        idx = int(neg_table[random.randint(0, len(neg_table) - 1)])
        if idx != target_idx:
            negs.append(idx)
    return negs

# ─── Sigmoid ──────────────────────────────────────────────────────────────────

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return np.where(x >= 0,
                    1 / (1 + np.exp(-x)),
                    np.exp(x) / (1 + np.exp(x)))

# ─── CBOW with Negative Sampling ──────────────────────────────────────────────

def train_cbow(corpus, V, embed_dim=100, window=3, neg_samples=5,
               epochs=5, lr=0.025):
    """
    Continuous Bag-of-Words with negative sampling.
    W_in  — context (input) embedding matrix   [V × D]
    W_out — center  (output) embedding matrix  [V × D]
    """
    W_in  = (np.random.rand(V, embed_dim) - 0.5) / embed_dim
    W_out = np.zeros((V, embed_dim))
    losses = []

    for epoch in range(epochs):
        epoch_loss = 0.0
        count = 0
        for doc in corpus:
            for i, center_idx in enumerate(doc):
                # Collect context window indices
                ctx_idxs = [doc[j]
                             for j in range(max(0, i - window),
                                            min(len(doc), i + window + 1))
                             if j != i]
                if not ctx_idxs:
                    continue
                ctx_arr = np.array(ctx_idxs, dtype=np.int32)

                # Hidden layer: mean of context vectors
                h       = W_in[ctx_arr].mean(axis=0)   # shape (D,)
                grad_h  = np.zeros(embed_dim)

                # Positive + negative samples
                negs    = get_negatives(center_idx, neg_samples)
                samples = [(center_idx, 1)] + [(n, 0) for n in negs]

                for word_idx, label in samples:
                    score     = sigmoid(np.dot(W_out[word_idx], h))
                    err       = label - score
                    epoch_loss -= (label * math.log(score + 1e-10) +
                                   (1 - label) * math.log(1 - score + 1e-10))
                    W_out[word_idx] += lr * err * h
                    grad_h          += err * W_out[word_idx]

                # Update each context word's input embedding
                for ctx_idx in ctx_arr:
                    W_in[ctx_idx] += lr * grad_h / len(ctx_idxs)

                count += 1

        avg_loss = epoch_loss / max(count, 1)
        losses.append(avg_loss)
        print(f"  [CBOW]  Epoch {epoch+1}/{epochs}  Loss: {avg_loss:.4f}")

    return W_in, W_out, losses

# ─── Skip-gram with Negative Sampling ────────────────────────────────────────

def train_skipgram(corpus, V, embed_dim=100, window=3, neg_samples=5,
                   epochs=5, lr=0.025):
    """
    Skip-gram with negative sampling.
    W_in  — center  (input)  embedding matrix  [V × D]
    W_out — context (output) embedding matrix  [V × D]
    """
    W_in  = (np.random.rand(V, embed_dim) - 0.5) / embed_dim
    W_out = np.zeros((V, embed_dim))
    losses = []

    for epoch in range(epochs):
        epoch_loss = 0.0
        count = 0
        for doc in corpus:
            for i, center_idx in enumerate(doc):
                ctx_idxs = [doc[j]
                             for j in range(max(0, i - window),
                                            min(len(doc), i + window + 1))
                             if j != i]
                h = W_in[center_idx]   # shape (D,)

                for ctx_idx in ctx_idxs:
                    negs    = get_negatives(ctx_idx, neg_samples)
                    samples = [(ctx_idx, 1)] + [(n, 0) for n in negs]

                    grad_h  = np.zeros(embed_dim)
                    for word_idx, label in samples:
                        score    = sigmoid(np.dot(W_out[word_idx], h))
                        err      = label - score
                        epoch_loss -= (label * math.log(score + 1e-10) +
                                       (1 - label) * math.log(1 - score + 1e-10))
                        W_out[word_idx] += lr * err * h
                        grad_h          += err * W_out[word_idx]

                    W_in[center_idx] += lr * grad_h
                    count += 1

        avg_loss = epoch_loss / max(count, 1)
        losses.append(avg_loss)
        print(f"  [SG]    Epoch {epoch+1}/{epochs}  Loss: {avg_loss:.4f}")

    return W_in, W_out, losses


# ─── Hyperparameter Experiments to find the best parameters───────────────────────────────────────────────

# EXPERIMENTS = [
#     {"embed_dim": 150, "window": 3, "neg_samples": 5},    # Config 4 — moderate increase
# {"embed_dim": 200, "window": 3, "neg_samples": 5},    # Config 5 — higher capacity
# {"embed_dim": 200, "window": 5, "neg_samples": 8},    # Config 6 — larger context
# {"embed_dim": 300, "window": 3, "neg_samples": 5},    # Config 7 — high dimension baseline
# {"embed_dim": 300, "window": 5, "neg_samples": 10},   # Config 8 — max balanced
# {"embed_dim": 300, "window": 8, "neg_samples": 15},   # Config 9 — stress test   # Config 3 — larger context
# ]

# cbow_results = []
# sg_results   = []

# for cfg in EXPERIMENTS:
#     label = f"dim={cfg['embed_dim']}, win={cfg['window']}, neg={cfg['neg_samples']}"
#     print(f"\n{'─'*60}")
#     print(f"CBOW  | {label}")
#     print(f"{'─'*60}")
#     W_in_c, W_out_c, loss_c = train_cbow(corpus, V, **cfg, epochs=5, lr=0.025)
#     cbow_results.append({"cfg": cfg, "W_in": W_in_c, "W_out": W_out_c, "losses": loss_c})

# for cfg in EXPERIMENTS:
#     label = f"dim={cfg['embed_dim']}, win={cfg['window']}, neg={cfg['neg_samples']}"
#     print(f"\n{'─'*60}")
#     print(f"SG    | {label}")
#     print(f"{'─'*60}")
#     W_in_s, W_out_s, loss_s = train_skipgram(corpus, V, **cfg, epochs=5, lr=0.025)
#     sg_results.append({"cfg": cfg, "W_in": W_in_s, "W_out": W_out_s, "losses": loss_s})

# # Best models: Config 1 (dim=50, win=2, neg=5)
# BEST      = 0
# cbow_vecs = cbow_results[BEST]["W_in"]
# sg_vecs   = sg_results[BEST]["W_in"]

# # ─── Training Loss Plot ───────────────────────────────────────────────────────

# import matplotlib.pyplot as plt

# exp_labels = [
#     f"dim={c['cfg']['embed_dim']}, win={c['cfg']['window']}, neg={c['cfg']['neg_samples']}"
#     for c in cbow_results
# ]
# palette = ['#38bdf8', '#f472b6', '#34d399']

# fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# fig.patch.set_facecolor('#0f172a')

# for ax in axes:
#     ax.set_facecolor('#1e293b')
#     for spine in ax.spines.values():
#         spine.set_color('#475569')
#     ax.tick_params(colors='#94a3b8')
#     ax.xaxis.label.set_color('#94a3b8')
#     ax.yaxis.label.set_color('#94a3b8')

# for i, (res, col) in enumerate(zip(cbow_results, palette)):
#     axes[0].plot(range(1, 6), res['losses'], marker='o',
#                  color=col, label=exp_labels[i], linewidth=2)
# axes[0].set_title("CBOW — Training Loss per Epoch", color='white', fontweight='bold')
# axes[0].set_xlabel("Epoch")
# axes[0].set_ylabel("Avg. Cross-Entropy Loss")
# axes[0].legend(fontsize=8, facecolor='#1e293b', labelcolor='white')
# axes[0].grid(alpha=0.2)

# for i, (res, col) in enumerate(zip(sg_results, palette)):
#     axes[1].plot(range(1, 6), res['losses'], marker='s',
#                  color=col, label=exp_labels[i], linewidth=2)
# axes[1].set_title("Skip-gram — Training Loss per Epoch", color='white', fontweight='bold')
# axes[1].set_xlabel("Epoch")
# axes[1].set_ylabel("Avg. Cross-Entropy Loss")
# axes[1].legend(fontsize=8, facecolor='#1e293b', labelcolor='white')
# axes[1].grid(alpha=0.2)

# fig.suptitle("Word2Vec Training Loss — All Hyperparameter Configurations",
#              color='white', fontsize=13, fontweight='bold')
# plt.tight_layout()
# plt.savefig('training_loss.png', dpi=150, bbox_inches='tight', facecolor='#0f172a')
# plt.close()
# print("[SAVED] training_loss.png")

# # ─── Hyperparameter Summary Table ────────────────────────────────────────────

# print("\n")
# header = f"{'Config':<10} {'Dim':>5} {'Window':>8} {'Neg':>5} {'CBOW Final Loss':>18} {'SG Final Loss':>15}"
# print(header)
# print("─" * len(header))
# for i, cfg in enumerate(EXPERIMENTS):
#     cl = cbow_results[i]['losses'][-1]
#     sl = sg_results[i]['losses'][-1]
#     print(f"{'Config '+str(i+1):<10} {cfg['embed_dim']:>5} {cfg['window']:>8} "
#           f"{cfg['neg_samples']:>5} {cl:>18.4f} {sl:>15.4f}")
    



# ─── Final Training (Best Configuration Only) ────────────────────────────────

BEST_CFG = {
    "embed_dim": 300,
    "window": 3,
    "neg_samples": 5
}

print(f"\n{'─'*60}")
print(f"FINAL MODEL TRAINING (BEST CONFIG)")
print(f"dim={BEST_CFG['embed_dim']}, win={BEST_CFG['window']}, neg={BEST_CFG['neg_samples']}")
print(f"{'─'*60}")

# Train CBOW
W_in_cbow, W_out_cbow, loss_cbow = train_cbow(
    corpus, V,
    embed_dim=BEST_CFG["embed_dim"],
    window=BEST_CFG["window"],
    neg_samples=BEST_CFG["neg_samples"],
    epochs=5,
    lr=0.025
)

# Train Skip-gram
W_in_sg, W_out_sg, loss_sg = train_skipgram(
    corpus, V,
    embed_dim=BEST_CFG["embed_dim"],
    window=BEST_CFG["window"],
    neg_samples=BEST_CFG["neg_samples"],
    epochs=5,
    lr=0.025
)

print("\nFinal Loss:")
print(f"CBOW: {loss_cbow[-1]:.4f}")
print(f"SG  : {loss_sg[-1]:.4f}")

cbow_vecs = W_in_cbow   # CBOW embeddings
sg_vecs   = W_in_sg     # Skip-gram embeddings


vec = sg_vecs[word2idx["lecture"]]
print(vec)
"""
Task 3: Semantic Analysis
"""

# ─── Cosine similarity ────────────────────────────────────────────────────────

def cosine_sim(v1, v2):
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))

def top_k_similar(word, embeddings, word2idx, idx2word, k=5):
    if word not in word2idx:
        print(f"  '{word}' not in vocabulary.")
        return []
    idx  = word2idx[word]
    vec  = embeddings[idx]
    sims = [(idx2word[i], cosine_sim(vec, embeddings[i]))
            for i in range(len(embeddings)) if i != idx]
    sims.sort(key=lambda x: -x[1])
    return sims[:k]

# ─── Nearest Neighbour Queries ────────────────────────────────────────────────

QUERY_WORDS = ["research", "student", "phd", "exam", "engineering"]

print("=" * 65)
print("TASK 3A — TOP-5 NEAREST NEIGHBOURS (COSINE SIMILARITY)")
print("=" * 65)

for model_name, vecs in [("CBOW", cbow_vecs), ("Skip-gram", sg_vecs)]:
    print(f"\n[{model_name}]")
    print(f"  {'Query Word':<15} {'Rank':<6} {'Neighbour':<25} {'Similarity':>10}")
    print(f"  {'─'*58}")
    for word in QUERY_WORDS:
        neighbors = top_k_similar(word, vecs, word2idx, idx2word, k=5)
        if neighbors:
            for rank, (neighbor, sim) in enumerate(neighbors, 1):
                qw = word if rank == 1 else ""
                print(f"  {qw:<15} {rank:<6} {neighbor:<25} {sim:>10.4f}")
            print()

# ─── Analogy Experiments ──────────────────────────────────────────────────────

def analogy(a, b, c, embeddings, word2idx, idx2word, k=5):
    """Solve a:b :: c:? via vector arithmetic vec(b) - vec(a) + vec(c)."""
    for w in [a, b, c]:
        if w not in word2idx:
            return [(f"'{w}' OOV", 0.0)]
    va, vb, vc = (embeddings[word2idx[a]],
                  embeddings[word2idx[b]],
                  embeddings[word2idx[c]])
    target  = vb - va + vc
    exclude = {word2idx[a], word2idx[b], word2idx[c]}
    sims    = [(idx2word[i], cosine_sim(target, embeddings[i]))
               for i in range(len(embeddings)) if i not in exclude]
    sims.sort(key=lambda x: -x[1])
    return sims[:k]

ANALOGIES = [
    # (a, b, c) → b - a + c ≈ ?
    ("undergraduate", "bachelor",    "postgraduate"),   # UG:BTech :: PG:?
    ("student",       "study",       "professor"),       # student:study :: professor:?
    ("computer",      "programming", "electrical"),      # CS:programming :: EE:?
    ("thesis",        "phd",         "dissertation"),    # thesis:PhD :: dissertation:?
]

ANALOGY_LABELS = [
    "undergraduate : bachelor  ::  postgraduate : ?",
    "student : study  ::  professor : ?",
    "computer : programming  ::  electrical : ?",
    "thesis : phd  ::  dissertation : ?",
]

print("\n" + "=" * 65)
print("TASK 3B — ANALOGY EXPERIMENTS")
print("=" * 65)

for model_name, vecs in [("CBOW", cbow_vecs), ("Skip-gram", sg_vecs)]:
    print(f"\n[{model_name}]")
    for (a, b, c), label in zip(ANALOGIES, ANALOGY_LABELS):
        result = analogy(a, b, c, vecs, word2idx, idx2word, k=5)
        print(f"\n  Analogy: {label}")
        print(f"  {'Rank':<6} {'Result Word':<25} {'Similarity':>10}")
        print(f"  {'─'*43}")
        for rank, (word, sim) in enumerate(result, 1):
            print(f"  {rank:<6} {word:<25} {sim:>10.4f}")



"""
Task 4: PCA and t-SNE Visualization
"""

# ─── Thematic word clusters ───────────────────────────────────────────────────

CLUSTERS = {
    "Academic Programs":  ["phd", "mtech", "btech", "undergraduate", "postgraduate",
                           "degree", "program", "course", "curriculum", "semester"],
    "Research":           ["research", "laboratory", "publication", "thesis",
                           "dissertation", "algorithm", "experiment", "analysis",
                           "methodology", "innovation"],
    "Teaching & Exam":    ["exam", "student", "lecture", "assignment", "grade",
                           "evaluation", "faculty", "professor", "teaching", "class"],
    "CS & AI Topics":     ["machine", "learning", "neural", "network", "data",
                           "computer", "algorithm", "system", "software", "programming"],
    "Engineering Depts":  ["electrical", "mechanical", "chemical", "bioscience",
                           "physics", "mathematics", "engineering", "department",
                           "technology", "science"],
}

COLORS = {
    "Academic Programs":  "#38bdf8",
    "Research":           "#f472b6",
    "Teaching & Exam":    "#34d399",
    "CS & AI Topics":     "#fbbf24",
    "Engineering Depts":  "#a78bfa",
}



def gather_plot_data(vecs, clusters, word2idx):
    words, vectors, labels = [], [], []
    for cluster_name, word_list in clusters.items():
        for w in word_list:
            if w in word2idx:
                words.append(w)
                vectors.append(vecs[word2idx[w]])
                labels.append(cluster_name)
    return words, np.array(vectors), labels

def style_ax(ax, title):
    ax.set_facecolor('#1e293b')
    for spine in ax.spines.values():
        spine.set_color('#475569')
    ax.tick_params(colors='#94a3b8')
    ax.set_title(title, color='white', fontweight='bold', fontsize=10)
    ax.grid(alpha=0.15, color='#475569')

def scatter_clusters(ax, coords, words, labels):
    for cluster_name, color in COLORS.items():
        mask = [i for i, l in enumerate(labels) if l == cluster_name]
        if mask:
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       color=color, s=65, alpha=0.88,
                       label=cluster_name, zorder=3)
    for i, word in enumerate(words):
        ax.annotate(word, (coords[i, 0], coords[i, 1]),
                    fontsize=6.5, color='#e2e8f0', alpha=0.88,
                    xytext=(3, 3), textcoords='offset points')

legend_patches = [mpatches.Patch(color=c, label=k) for k, c in COLORS.items()]

# ─── PCA Visualization ───────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.patch.set_facecolor('#0f172a')
fig.suptitle("PCA — 2D Word Embedding Projection (CBOW vs Skip-gram)",
             color='white', fontsize=13, fontweight='bold')

for ax, (model_name, vecs) in zip(axes, [("CBOW", cbow_vecs), ("Skip-gram", sg_vecs)]):
    words, vectors, labels = gather_plot_data(vecs, CLUSTERS, word2idx)
    pca    = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(vectors)
    style_ax(ax, f"{model_name} — PCA")
    scatter_clusters(ax, coords, words, labels)
    var = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({var[0]*100:.1f}% var)", color='#94a3b8')
    ax.set_ylabel(f"PC2 ({var[1]*100:.1f}% var)", color='#94a3b8')

fig.legend(handles=legend_patches, loc='lower center', ncol=5,
           facecolor='#1e293b', labelcolor='white', fontsize=8,
           bbox_to_anchor=(0.5, -0.04))
plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig('pca_visualization.png', dpi=150, bbox_inches='tight', facecolor='#0f172a')
plt.close()
print("[SAVED] pca_visualization.png")

# ─── t-SNE Visualization ─────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.patch.set_facecolor('#0f172a')
fig.suptitle("t-SNE — 2D Word Embedding Projection (CBOW vs Skip-gram)",
             color='white', fontsize=13, fontweight='bold')

for ax, (model_name, vecs) in zip(axes, [("CBOW", cbow_vecs), ("Skip-gram", sg_vecs)]):
    words, vectors, labels = gather_plot_data(vecs, CLUSTERS, word2idx)
    perp   = min(5, len(vectors) - 1)
    tsne   = TSNE(n_components=2, perplexity=perp,
                  max_iter=1000, learning_rate='auto',
                  init='random', random_state=42)
    coords = tsne.fit_transform(vectors)
    style_ax(ax, f"{model_name} — t-SNE")
    scatter_clusters(ax, coords, words, labels)
    ax.set_xlabel("t-SNE Dim 1", color='#94a3b8')
    ax.set_ylabel("t-SNE Dim 2", color='#94a3b8')

fig.legend(handles=legend_patches, loc='lower center', ncol=5,
           facecolor='#1e293b', labelcolor='white', fontsize=8,
           bbox_to_anchor=(0.5, -0.04))
plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig('tsne_visualization.png', dpi=150, bbox_inches='tight', facecolor='#0f172a')
plt.close()
print("[SAVED] tsne_visualization.png")