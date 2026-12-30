# Cross-Lingual Transfer from English Crisis Data for Multi-Label Classification of
# Humanitarian Needs in Turkish Earthquake Tweets
# Noor E Muneeba (2600460906), YCEN106 Natural Language Processing, Istanbul Arel University
# Python export of notebook/NLP_Project_Final.ipynb. Colab shell/magic lines are commented out.
# The notebook is the reference version; run it in Google Colab with a GPU.


# ============================================================================
# Cross-Lingual Transfer from English Crisis Data for Multi-Label Classification of Humanitarian Needs in Turkish Earthquake Tweets
# ============================================================================

# ============================================================================
# 1. Environment setup
# ============================================================================
# GPU check, Google Drive, project folders, extra package
# !nvidia-smi -L
# !pip install -q iterative-stratification
import os, sys, json, platform, torch
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> GPU, then Run all again."
from google.colab import drive
drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/NLP_Project'           # configurable project path
for d in ['data', 'checkpoints', 'runs', 'results']:
    os.makedirs(f'{ROOT}/{d}', exist_ok=True)
import transformers, datasets, sklearn, pandas, numpy, matplotlib
ENV = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
       "gpu": torch.cuda.get_device_name(0), "transformers": transformers.__version__, "datasets": datasets.__version__,
       "scikit-learn": sklearn.__version__, "pandas": pandas.__version__, "numpy": numpy.__version__}
json.dump(ENV, open(f'{ROOT}/results/environment.json', 'w'), indent=2)
print(json.dumps(ENV, indent=2))

# ============================================================================
# 2. Data access: Deprem Yapay Zeka intent dataset v1.3 (Turkish, primary)
# ============================================================================
import pandas as pd
from datasets import load_dataset
try:
    deprem = load_dataset("deprem-private/intent_train_v13_anonymized", split="train")
except Exception as e:
    print("Loading failed, a Hugging Face login may be needed:", e)
    from huggingface_hub import notebook_login; notebook_login()
    raise SystemExit("Log in above (or add HF_TOKEN in Colab Secrets), then run this cell again.")
tr_df = deprem.to_pandas().rename(columns={"image_url": "text"})   # the tweet text is stored in 'image_url'
print("Shape:", tr_df.shape, "| columns:", tr_df.columns.tolist())
print("\nRaw label counts:"); print(tr_df.explode("label")["label"].value_counts())
print("\nLabels per tweet:"); print(tr_df["label"].apply(len).value_counts().sort_index())

# ============================================================================
# 3. Audit, de-duplication, near-duplicate grouping and personal-data masking
# ============================================================================
import re, numpy as np, pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from scipy.sparse.csgraph import connected_components

df = tr_df.copy()
df["row_id"] = np.arange(len(df))
df["text"] = df["text"].fillna("").astype(str)
df["mean_conf"] = df["label_confidence"].apply(lambda c: float(np.mean(c)))
print("Blank texts:", (df["text"].str.strip() == "").sum())
print("Rows with a repeated label:", df["label"].apply(lambda l: len(l) != len(set(l))).sum())
mixed = df[df["label"].apply(lambda l: "Alakasiz" in l and len(l) > 1)]
print("Rows with Alakasiz + another label:", len(mixed))
print("\nConfidence values (all labels):")
print(pd.Series(np.concatenate(df["label_confidence"].values)).round(3).value_counts())

df["text_strip"] = df["text"].str.strip()
df["label_key"] = df["label"].apply(lambda l: "|".join(sorted(l)))
n_exact = len(df) - df["text_strip"].nunique()
n_conflict = (df.groupby("text_strip")["label_key"].nunique() > 1).sum()
df = (df.sort_values(["mean_conf", "row_id"], ascending=[False, True])
        .drop_duplicates("text_strip").sort_values("row_id").reset_index(drop=True))
print(f"\nExact duplicates removed: {n_exact} | duplicate texts with conflicting labels: {n_conflict}")
print("Tweets after exact de-duplication:", len(df))

def norm_key(t):
    t = t.lower()
    t = re.sub(r"^rt\s+@\w+:?", " ", t)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = re.sub(r"\d+", " ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

df["norm"] = df["text"].apply(norm_key)
X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2).fit_transform(df["norm"])
SIM = 0.90
A = NearestNeighbors(radius=1 - SIM, metric="cosine").fit(X).radius_neighbors_graph(X, mode="connectivity")
n_groups, df["group_id"] = connected_components(A, directed=False)
gsize = df["group_id"].value_counts()
print(f"\nNear-duplicate groups: {n_groups} | tweets in groups of size>1: {(df['group_id'].map(gsize) > 1).sum()}")
print("Largest group sizes:", gsize.head(10).tolist())

def mask_pii(t):
    t = re.sub(r"https?://\S+|www\.\S+", "[URL]", t)
    t = re.sub(r"@\w+", "[USER]", t)
    t = re.sub(r"\+?\d[\d\s\-()]{8,}\d", "[PHONE]", t)
    t = re.sub(r"\b(no|kapı no|daire)\s*[:.]?\s*\d+[a-zA-Z]?\b", r"\1 [NUM]", t, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip()
df["text_masked"] = df["text"].apply(mask_pii)
for t in df["text_masked"].head(3): print(" ", t[:150])

# ============================================================================
# 4. Label map (K = 12) and leakage-aware grouped 70/15/15 split (saved manifest)
# ============================================================================
import json, os
from sklearn.preprocessing import MultiLabelBinarizer
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

LABEL_MAP = {"Cenaze": "Diger_Ihtiyac", "Tuvalet": "Diger_Ihtiyac"}
df["labels"] = df["label"].apply(lambda l: sorted({LABEL_MAP.get(x, x) for x in l}))
counts = Counter(x for l in df["labels"] for x in l)
LABELS = [k for k, _ in counts.most_common()]
mlb = MultiLabelBinarizer(classes=LABELS)
Y = mlb.fit_transform(df["labels"])
print("Final label set (K = %d):" % len(LABELS), LABELS)

GY = pd.DataFrame(Y, columns=LABELS).groupby(df["group_id"].values).max()
gids, gY = GY.index.values, GY.values
s1 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
trva, te = next(s1.split(np.zeros(len(gY)), gY))
s2 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=42)
tr, va = next(s2.split(np.zeros(len(trva)), gY[trva]))
split_of = {}
split_of.update({g: "train" for g in gids[trva][tr]})
split_of.update({g: "val" for g in gids[trva][va]})
split_of.update({g: "test" for g in gids[te]})
df["split"] = df["group_id"].map(split_of)

assert df.groupby("group_id")["split"].nunique().max() == 1
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert not set(df.loc[df.split == a, "norm"]) & set(df.loc[df.split == b, "norm"]) - {""}, (a, b)
print("Leakage checks passed: no group or normalised text appears in two splits.")

table = pd.DataFrame({s: pd.DataFrame(Y[df.split.values == s], columns=LABELS).sum()
                      for s in ["train", "val", "test"]})
table.loc["#tweets"] = df["split"].value_counts()[["train", "val", "test"]].values
print(table)

DATA = f"{ROOT}/data"
df[["row_id", "group_id", "split"]].to_csv(f"{DATA}/split_manifest_v1.csv", index=False)
df[["row_id", "group_id", "split", "text_masked", "labels", "mean_conf"]].to_parquet(f"{DATA}/deprem_clean_v1.parquet")
json.dump({"labels": LABELS, "label_map": LABEL_MAP, "near_dup_similarity": SIM, "split_seed": 42},
          open(f"{DATA}/label_config_v1.json", "w"), ensure_ascii=False, indent=2)
table.to_csv(f"{ROOT}/results/split_label_counts.csv")
print("Saved manifest, clean data, label config and count table to", DATA)

# ============================================================================
# 5. Exploratory data analysis (Turkish and English data)
# ============================================================================
import matplotlib.pyplot as plt
FIG = f"{ROOT}/results"
EN = {"Enkaz Kaldirma": "Rescue/debris", "Barınma": "Shelter", "Alakasiz": "Irrelevant", "Yemek": "Food",
      "Isinma": "Heating", "Giysi": "Clothing", "Arama Ekipmani": "Search equip.", "Saglik": "Health",
      "Elektrik Kaynagi": "Power source", "Su": "Water", "Lojistik": "Logistics", "Diger_Ihtiyac": "Other need"}
names = [EN.get(l, l) for l in LABELS]

ax = table.drop("#tweets").set_axis(names).plot.barh(figsize=(8, 5), log=True)
ax.invert_yaxis(); ax.set_xlabel("Tweets (log scale)"); ax.set_title("Label frequency per split")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_label_freq.png", dpi=200); plt.show()

ax = df["labels"].apply(len).value_counts().sort_index().plot.bar(figsize=(5, 3.5), rot=0)
ax.set_xlabel("Labels per tweet"); ax.set_ylabel("Tweets"); ax.set_title("Label cardinality")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_labels_per_tweet.png", dpi=200); plt.show()

C = Y.T @ Y
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(np.log1p(C), cmap="Blues")
ax.set_xticks(range(len(names)), names, rotation=60, ha="right"); ax.set_yticks(range(len(names)), names)
for i in range(len(names)):
    for j in range(len(names)):
        ax.text(j, i, C[i, j], ha="center", va="center", fontsize=6)
ax.set_title("Label co-occurrence (counts)")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_cooccurrence.png", dpi=200); plt.show()

try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
    df["n_tokens"] = [len(x) for x in tok(df["text_masked"].tolist())["input_ids"]]
    ax = df["n_tokens"].plot.hist(bins=50, figsize=(6, 3.5))
    ax.axvline(128, color="red", ls="--", label="max_len = 128"); ax.legend()
    ax.set_xlabel("XLM-R tokens per tweet"); ax.set_title("Tweet length")
    plt.tight_layout(); plt.savefig(f"{FIG}/eda_token_length.png", dpi=200); plt.show()
    print("Token length percentiles (50/90/95/99):", np.percentile(df["n_tokens"], [50, 90, 95, 99]).round())
    print("Share of tweets longer than 128 tokens: %.2f%%" % (100 * (df["n_tokens"] > 128).mean()))
except Exception as e:
    print("Tokenizer step skipped:", e)

humaid = {e: load_dataset("QCRI/HumAID-event-type", e) for e in ["earthquake", "fire", "flood", "hurricane"]}
hum = pd.concat([humaid[e][s].to_pandas().assign(event_type=e, split=s) for e in humaid for s in humaid[e]])
print("\nHumAID total:", len(hum))
print(pd.crosstab(hum["class_label"], hum["split"]).sort_values("train", ascending=False))

# ============================================================================
# 6. Reload the saved split and define evaluation utilities
# ============================================================================
import json, time, numpy as np, pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score, precision_recall_fscore_support

DATA, RES = f"{ROOT}/data", f"{ROOT}/results"
cfg = json.load(open(f"{DATA}/label_config_v1.json"))
LABELS = cfg["labels"]
mlb = MultiLabelBinarizer(classes=LABELS).fit([LABELS])
clean = pd.read_parquet(f"{DATA}/deprem_clean_v1.parquet")
tr, va, te = (clean[clean.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
Ytr, Yva, Yte = (mlb.transform(d["labels"]) for d in (tr, va, te))
print("train/val/test:", len(tr), len(va), len(te), "| K =", len(LABELS))

GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)
def tune_thresholds(y_true, probs):
    """Per-class decision threshold that maximises F1 on the VALIDATION set."""
    return np.array([GRID[np.argmax([f1_score(y_true[:, k], probs[:, k] >= t, zero_division=0) for t in GRID])]
                     for k in range(y_true.shape[1])])

def evaluate(y_true, probs, th):
    pred = (probs >= th).astype(int)
    p, r, f, s = precision_recall_fscore_support(y_true, pred, zero_division=0)
    per = pd.DataFrame({"label": LABELS, "precision": p, "recall": r, "f1": f, "support": s}).round(4)
    summ = {"macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
            "micro_f1": f1_score(y_true, pred, average="micro", zero_division=0),
            "macro_f1@0.5": f1_score(y_true, (probs >= 0.5).astype(int), average="macro", zero_division=0)}
    return {k: round(float(v), 4) for k, v in summ.items()}, per

def save_result(name, split, summ, per, th=None, extra=None):
    out = {"run": name, "split": split, **summ, "thresholds": None if th is None else th.tolist(), **(extra or {})}
    json.dump(out, open(f"{RES}/{name}_{split}.json", "w"), indent=2)
    per.to_csv(f"{RES}/{name}_{split}_perclass.csv", index=False)

# ============================================================================
# 7. Reference baseline 1: TF-IDF (character n-grams) + one-vs-rest logistic regression
# ============================================================================
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

t0 = time.time()
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200_000)
Xtr = vec.fit_transform(tr["text_masked"])          # vocabulary from TRAIN only
Xva, Xte = vec.transform(va["text_masked"]), vec.transform(te["text_masked"])
tfidf = OneVsRestClassifier(LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000), n_jobs=-1).fit(Xtr, Ytr)
train_time = time.time() - t0

p_va, p_te = tfidf.predict_proba(Xva), tfidf.predict_proba(Xte)
th_tfidf = tune_thresholds(Yva, p_va)                    # thresholds chosen on validation only
for split, y, p in [("val", Yva, p_va), ("test", Yte, p_te)]:
    summ, per = evaluate(y, p, th_tfidf)
    save_result("TFIDF_LR", split, summ, per, th_tfidf, {"train_time_s": round(train_time, 1), "n_features": Xtr.shape[1]})
    print(f"TF-IDF + LR [{split}]:", summ)
print(f"Training time: {train_time:.1f} s | features: {Xtr.shape[1]}")
print(per)

# ============================================================================
# 8. XLM-RoBERTa model, data pipeline and generic training loop (shared by B0 and E1)
# ============================================================================
import os, gc, time, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup, set_seed

DEVICE, MODEL_NAME, MAX_LEN = "cuda", "xlm-roberta-base", 128
LOCAL_CKPT = "/content/ckpt"; os.makedirs(LOCAL_CKPT, exist_ok=True)   # fast local disk; best runs copied to Drive
tok = AutoTokenizer.from_pretrained(MODEL_NAME)

class TextDS(Dataset):
    def __init__(self, texts, y=None):
        self.enc = tok(list(texts), truncation=True, max_length=MAX_LEN)
        self.y = y
    def __len__(self):
        return len(self.enc["input_ids"])
    def __getitem__(self, i):
        item = {"input_ids": self.enc["input_ids"][i], "attention_mask": self.enc["attention_mask"][i]}
        if self.y is not None:
            item["labels"] = self.y[i]
        return item

def collate(batch):
    labels = [b.pop("labels") for b in batch] if "labels" in batch[0] else None
    out = tok.pad(batch, return_tensors="pt")                # dynamic padding per batch
    if labels is not None:
        out["labels"] = torch.tensor(np.array(labels))
    return out

class Classifier(nn.Module):
    """XLM-R encoder -> first-token (<s>/[CLS]) vector -> dropout -> linear head with n_out logits."""
    def __init__(self, n_out, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL_NAME)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.encoder.config.hidden_size, n_out)
    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(self.drop(h))

@torch.no_grad()
def predict_logits(model, loader):
    model.eval(); outs = []
    for b in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            outs.append(model(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE)).float().cpu())
    return torch.cat(outs)

def train_model(run_name, train_texts, train_y, val_texts, val_y, n_out, task="multilabel",
                lr=2e-5, epochs=5, patience=2, batch_size=16, seed=42, init_encoder=None,
                pos_weight=None, warmup=0.1, weight_decay=0.01):
    """Generic fine-tuning loop used for B0, E1 (both stages) and later runs."""
    set_seed(seed)
    model = Classifier(n_out).to(DEVICE)
    if init_encoder:                                         # E1: start from the HumAID-tuned encoder
        model.encoder.load_state_dict(torch.load(init_encoder, map_location="cpu"))
    tr_dl = DataLoader(TextDS(train_texts, train_y), batch_size=batch_size, shuffle=True,
                       collate_fn=collate, generator=torch.Generator().manual_seed(seed))
    va_dl = DataLoader(TextDS(val_texts), batch_size=64, collate_fn=collate)
    yv = torch.tensor(val_y)
    pw = None if pos_weight is None else pos_weight.to(DEVICE)

    def loss_fn(logits, y, pw_=pw):
        if task == "multilabel":
            return F.binary_cross_entropy_with_logits(logits, y.float(), pos_weight=pw_)
        return F.cross_entropy(logits, y.long())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total = epochs * len(tr_dl)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * total), total)
    scaler = torch.amp.GradScaler("cuda")
    writer = SummaryWriter(f"{ROOT}/runs/{run_name}")
    ckpt = f"{LOCAL_CKPT}/{run_name}.pt"
    best, bad, step, hist, best_logits = -1.0, 0, 0, [], None
    torch.cuda.reset_peak_memory_stats()

    for ep in range(1, epochs + 1):
        model.train(); t0, ep_loss = time.time(), 0.0
        for b in tr_dl:
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE))
            loss = loss_fn(logits.float(), b["labels"].to(DEVICE))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            ep_loss += loss.item(); step += 1
            if step % 20 == 0:
                writer.add_scalar("train/loss_step", loss.item(), step)
                writer.add_scalar("train/lr", sched.get_last_lr()[0], step)
        ep_time = time.time() - t0

        vlog = predict_logits(model, va_dl)
        vloss = loss_fn(vlog, yv, None if pw is None else pw.cpu()).item()
        if task == "multilabel":
            vpred = (torch.sigmoid(vlog).numpy() >= 0.5).astype(int)
            vf1 = f1_score(val_y, vpred, average="macro", zero_division=0)   # early stopping at fixed 0.5
        else:
            vf1 = f1_score(val_y, vlog.argmax(1).numpy(), average="macro", zero_division=0)
        hist.append({"epoch": ep, "train_loss": ep_loss / len(tr_dl), "val_loss": vloss,
                     "val_macro_f1": vf1, "epoch_time_s": ep_time})
        for k in ["train_loss", "val_loss", "val_macro_f1"]:
            writer.add_scalar(f"epoch/{k}", hist[-1][k], ep)
        print(f"[{run_name}] epoch {ep}: train_loss={hist[-1]['train_loss']:.4f} "
              f"val_loss={vloss:.4f} val_macroF1@0.5={vf1:.4f} ({ep_time:.0f}s)")
        if vf1 > best:
            best, bad, best_logits = vf1, 0, vlog
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= patience:
                print("Early stopping."); break

    writer.close()
    info = {"run": run_name, "lr": lr, "seed": seed, "best_epoch": int(np.argmax([h["val_macro_f1"] for h in hist]) + 1),
            "epochs_run": len(hist), "history": hist, "ckpt": ckpt,
            "n_params": sum(p.numel() for p in model.parameters()),
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "mean_epoch_time_s": round(float(np.mean([h["epoch_time_s"] for h in hist])), 1)}
    del model; gc.collect(); torch.cuda.empty_cache()
    return info, best_logits

# Positive-class weights for BCE: sqrt(#neg / #pos) from TRAIN counts (sqrt keeps rare-class weights stable)
pos = Ytr.sum(0)
POS_WEIGHT = torch.tensor(np.sqrt((len(Ytr) - pos) / pos), dtype=torch.float32)
print(pd.Series(POS_WEIGHT.numpy().round(2), index=LABELS))

# ============================================================================
# 9. Final training configuration (10 epochs, patience 3, seeds 13/42/2026) and resumable helpers
# ============================================================================
import os, re, json, math, time, shutil, numpy as np, pandas as pd, torch
EPOCHS, PATIENCE, SEEDS = 10, 3, [13, 42, 2026]       # revised budget (Section 5.6 of the paper)
CKPT_DRIVE = f"{ROOT}/checkpoints"; os.makedirs(CKPT_DRIVE, exist_ok=True)
EN = {"Enkaz Kaldirma": "Rescue/debris", "Barınma": "Shelter", "Alakasiz": "Irrelevant", "Yemek": "Food",
      "Isinma": "Heating", "Giysi": "Clothing", "Arama Ekipmani": "Search equip.", "Saglik": "Health",
      "Elektrik Kaynagi": "Power source", "Su": "Water", "Lojistik": "Logistics", "Diger_Ihtiyac": "Other need"}

def mask_pii(t):                                        # same masking rules as Section 2.4
    t = re.sub(r"https?://\S+|www\.\S+", "[URL]", str(t))
    t = re.sub(r"@\w+", "[USER]", t)
    t = re.sub(r"\+?\d[\d\s\-()]{8,}\d", "[PHONE]", t)
    t = re.sub(r"\b(no|kapı no|daire)\s*[:.]?\s*\d+[a-zA-Z]?\b", r"\1 [NUM]", t, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip()

def done(name, split="val"):
    return os.path.exists(f"{RES}/{name}_{split}.json")
def load_res(name, split="val"):
    return json.load(open(f"{RES}/{name}_{split}.json"))
def ckpt_file(name):
    for p in [f"{LOCAL_CKPT}/{name}.pt", f"{CKPT_DRIVE}/{name}.pt"]:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"No checkpoint for {name}. Delete {RES}/{name}_val.json and run it again.")
def keep_on_drive(name):
    src, dst = f"{LOCAL_CKPT}/{name}.pt", f"{CKPT_DRIVE}/{name}.pt"
    if os.path.exists(src) and not os.path.exists(dst):
        shutil.copy(src, dst)

def run_turkish(run_name, lr, seed, init_encoder=None):
    """Turkish fine-tuning (B0, or E1 stage 2). Skips runs that are already finished (resumable)."""
    if done(run_name):
        r = load_res(run_name); print(f"[{run_name}] already trained: VAL macro-F1 {r['macro_f1']}"); return r
    info, vlog = train_model(run_name, tr["text_masked"], Ytr, va["text_masked"], Yva, len(LABELS), lr=lr, seed=seed,
                             init_encoder=init_encoder, pos_weight=POS_WEIGHT, epochs=EPOCHS, patience=PATIENCE)
    vprob = torch.sigmoid(vlog).numpy()
    th = tune_thresholds(Yva, vprob)
    summ, per = evaluate(Yva, vprob, th)
    save_result(run_name, "val", summ, per, th, info)
    np.save(f"{RES}/{run_name}_val_probs.npy", vprob)
    print(f"[{run_name}] VAL:", summ, "| best epoch", info["best_epoch"])
    return load_res(run_name)

def test_once(name):
    """Single test evaluation of a frozen run, with its validation-chosen thresholds."""
    if done(name, "test"):
        return load_res(name, "test")
    th = np.array(load_res(name)["thresholds"])
    model = Classifier(len(LABELS)).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_file(name), map_location="cpu"))
    te_dl = DataLoader(TextDS(te["text_masked"]), batch_size=64, collate_fn=collate)
    tprob = torch.sigmoid(predict_logits(model, te_dl)).numpy()
    summ, per = evaluate(Yte, tprob, th)
    save_result(name, "test", summ, per, th)
    np.save(f"{RES}/{name}_test_probs.npy", tprob)
    del model; gc.collect(); torch.cuda.empty_cache()
    print(f"[{name}] TEST:", summ)
    return load_res(name, "test")
print("Checkpoint 2 helpers ready.")

# ============================================================================
# 10. B0 (Turkish only): learning-rate selection on VALIDATION (seed 42)
# ============================================================================
# B0 with the revised budget: learning rate chosen on VALIDATION from {3e-5, 5e-5} (seed 42)
LR_GRID = [3e-5, 5e-5]
for lr in LR_GRID:
    name = f"B0_lr{lr:.0e}_s42"
    run_turkish(name, lr, seed=42)
    keep_on_drive(name)                                 # survives a Colab restart

val = {lr: load_res(f"B0_lr{lr:.0e}_s42")["macro_f1"] for lr in LR_GRID}
LR_FINAL = max(val, key=val.get)
json.dump({"LR_FINAL": LR_FINAL, "val_macro_f1": {str(k): v for k, v in val.items()},
           "epochs": EPOCHS, "patience": PATIENCE, "selected_by": "validation macro-F1, seed 42"},
          open(f"{RES}/selected_config_v2.json", "w"), indent=2)
print("Validation macro-F1:", val, "-> LR_FINAL =", LR_FINAL, "(frozen for B0 AND E1)")
for lr in LR_GRID:                                      # free Drive space: delete the losing checkpoint
    p = f"{CKPT_DRIVE}/B0_lr{lr:.0e}_s42.pt"
    if lr != LR_FINAL and os.path.exists(p):
        os.remove(p)

# ============================================================================
# 11. B0: three seeds with the frozen configuration, single test evaluation each
# ============================================================================
# B0 for all three seeds with the frozen configuration, each evaluated once on TEST
LR_FINAL = json.load(open(f"{RES}/selected_config_v2.json"))["LR_FINAL"]
for seed in SEEDS:
    name = f"B0_lr{LR_FINAL:.0e}_s{seed}"
    if done(name, "test"):
        print(name, "already finished"); continue
    run_turkish(name, LR_FINAL, seed)
    test_once(name)

# ============================================================================
# 12. HumAID (English) data for the E1 intermediate stage
# ============================================================================
from datasets import load_dataset
from sklearn.model_selection import train_test_split
events = ["earthquake", "fire", "flood", "hurricane"]
hd = {e: load_dataset("QCRI/HumAID-event-type", e) for e in events}
h_train = pd.concat([hd[e]["train"].to_pandas().assign(event=e) for e in events], ignore_index=True)
h_dev = pd.concat([hd[e]["dev"].to_pandas().assign(event=e) for e in events], ignore_index=True)
H_CLASSES = sorted(h_train["class_label"].unique()); cid = {c: i for i, c in enumerate(H_CLASSES)}

# Fixed stratified subset of 20,000 English training tweets (same subset for every seed)
h_sub, _ = train_test_split(h_train, train_size=20000, stratify=h_train["class_label"], random_state=42)
h_sub = h_sub.reset_index(drop=True)
for d in (h_sub, h_dev):
    d["text_masked"] = d["tweet_text"].apply(mask_pii)
yh_tr, yh_dev = h_sub["class_label"].map(cid).values, h_dev["class_label"].map(cid).values
h_sub[["tweet_id", "event", "class_label"]].to_csv(f"{DATA}/humaid_subset20k_manifest.csv", index=False)
print("HumAID classes:", H_CLASSES)
print("Subset:", len(h_sub), "| dev:", len(h_dev)); print(h_sub["class_label"].value_counts())

# ============================================================================
# 13. E1 (candidate): English HumAID stage → identical Turkish fine-tuning (3 seeds)
# ============================================================================
# E1 = stage 1 (English HumAID, 10-way softmax, 2 epochs) -> keep encoder, drop head -> stage 2 (Turkish, same as B0)
import inspect
LR_FINAL = json.load(open(f"{RES}/selected_config_v2.json"))["LR_FINAL"]
assert EPOCHS == 10 and "EPOCHS" in inspect.getsource(run_turkish)   # same budget as B0

def source_stage(seed):
    enc_path = f"{LOCAL_CKPT}/E1src_s{seed}_encoder.pt"
    if os.path.exists(enc_path):
        return enc_path
    name = f"E1src_s{seed}"
    info, _ = train_model(name, h_sub["text_masked"], yh_tr, h_dev["text_masked"], yh_dev, len(H_CLASSES),
                          task="multiclass", lr=2e-5, epochs=2, patience=2, batch_size=16, seed=seed)
    sd = torch.load(info["ckpt"], map_location="cpu")
    torch.save({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}, enc_path)  # encoder only
    os.remove(info["ckpt"])
    json.dump({k: info[k] for k in ["run", "seed", "history", "best_epoch", "mean_epoch_time_s", "peak_gpu_mem_gb"]},
              open(f"{RES}/{name}_source.json", "w"), indent=2)
    return enc_path

for seed in SEEDS:
    name = f"E1_lr{LR_FINAL:.0e}_s{seed}"
    if done(name, "test"):
        print(name, "already finished"); continue
    enc = None if done(name) else source_stage(seed)
    run_turkish(name, LR_FINAL, seed, init_encoder=enc)
    if seed == 42:
        keep_on_drive(name)                             # used later for the inference demo
    test_once(name)
    if enc and os.path.exists(enc):
        os.remove(enc)

# ============================================================================
# 14. Reference baseline 2: BiGRU + additive attention trained from scratch (3 seeds)
# ============================================================================
# Reference model 2: 2-layer BiGRU + additive attention, trained from scratch (word vocabulary from TRAIN only)
from collections import Counter
def wtok(t):
    return re.findall(r"\w+|[^\w\s]", t.lower())
cnt = Counter(w for t in tr["text_masked"] for w in wtok(t))
itos = ["<pad>", "<unk>"] + sorted(w for w, c in cnt.items() if c >= 2)
stoi = {w: i for i, w in enumerate(itos)}
MAXW = 80
def encode(texts):
    ids = [([stoi.get(w, 1) for w in wtok(t)][:MAXW] or [1]) for t in texts]
    X = torch.zeros(len(ids), MAXW, dtype=torch.long)
    for i, x in enumerate(ids):
        X[i, :len(x)] = torch.tensor(x)
    return X, torch.tensor([len(x) for x in ids])
(Xg_tr, Lg_tr), (Xg_va, Lg_va), (Xg_te, Lg_te) = (encode(d["text_masked"]) for d in (tr, va, te))
print("BiGRU vocabulary size:", len(itos))

class BiGRUAttn(nn.Module):
    def __init__(self, V, K, emb=128, hid=128, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.gru = nn.GRU(emb, hid, num_layers=2, bidirectional=True, batch_first=True, dropout=drop)
        self.att_W, self.att_v = nn.Linear(2 * hid, 2 * hid), nn.Linear(2 * hid, 1, bias=False)
        self.drop, self.out = nn.Dropout(drop), nn.Linear(2 * hid, K)
    def forward(self, x, lengths):                      # x: B x T word IDs -> logits B x K
        e = self.drop(self.emb(x))
        packed = nn.utils.rnn.pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = nn.utils.rnn.pad_packed_sequence(self.gru(packed)[0], batch_first=True, total_length=x.size(1))
        score = self.att_v(torch.tanh(self.att_W(h))).squeeze(-1)          # additive attention, B x T
        mask = torch.arange(x.size(1), device=x.device)[None, :] < lengths.to(x.device)[:, None]
        a = torch.softmax(score.masked_fill(~mask, -1e9), dim=1)
        return self.out(self.drop((a.unsqueeze(-1) * h).sum(1)))

def run_bigru(seed, epochs=30, patience=4, lr=1e-3, bs=64):
    name = f"BiGRU_s{seed}"
    if done(name, "test"):
        print(name, "already finished"); return
    torch.manual_seed(seed); np.random.seed(seed)
    m = BiGRUAttn(len(itos), len(LABELS)).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    Yt, pw, g = torch.tensor(Ytr, dtype=torch.float32), POS_WEIGHT.to(DEVICE), torch.Generator().manual_seed(seed)
    def probs(X, L):
        m.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                out.append(torch.sigmoid(m(X[i:i + 256].to(DEVICE), L[i:i + 256])).cpu())
        return torch.cat(out).numpy()
    best, bad, hist, t0 = -1.0, 0, [], time.time()
    for ep in range(1, epochs + 1):
        m.train(); perm, tot = torch.randperm(len(Xg_tr), generator=g), 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            loss = F.binary_cross_entropy_with_logits(m(Xg_tr[idx].to(DEVICE), Lg_tr[idx]), Yt[idx].to(DEVICE), pos_weight=pw)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += loss.item()
        vf1 = f1_score(Yva, (probs(Xg_va, Lg_va) >= 0.5).astype(int), average="macro", zero_division=0)
        hist.append({"epoch": ep, "train_loss": tot / math.ceil(len(perm) / bs), "val_macro_f1": float(vf1)})
        if vf1 > best:
            best, bad = vf1, 0; torch.save(m.state_dict(), f"{LOCAL_CKPT}/{name}.pt")
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(torch.load(f"{LOCAL_CKPT}/{name}.pt"))
    pv, pt = probs(Xg_va, Lg_va), probs(Xg_te, Lg_te)
    th = tune_thresholds(Yva, pv)                       # thresholds from validation only
    info = {"seed": seed, "epochs_run": len(hist), "best_epoch": int(np.argmax([h["val_macro_f1"] for h in hist]) + 1),
            "history": hist, "n_params": sum(p.numel() for p in m.parameters()), "train_time_s": round(time.time() - t0, 1)}
    for split, y, p in [("val", Yva, pv), ("test", Yte, pt)]:
        summ, per = evaluate(y, p, th); save_result(name, split, summ, per, th, info)
        np.save(f"{RES}/{name}_{split}_probs.npy", p); print(f"[{name}] {split}:", summ)

for s in SEEDS:
    run_bigru(s)

# ============================================================================
# 15. Results: main comparison, B0 vs E1 decision rule, per-class results, learning curves, resources
# ============================================================================
import matplotlib.pyplot as plt
LR_FINAL = json.load(open(f"{RES}/selected_config_v2.json"))["LR_FINAL"]
MODELS = {"TF-IDF + LR": ["TFIDF_LR"],
          "BiGRU + attention": [f"BiGRU_s{s}" for s in SEEDS],
          "B0: XLM-R, Turkish only": [f"B0_lr{LR_FINAL:.0e}_s{s}" for s in SEEDS],
          "E1: XLM-R, HumAID -> Turkish": [f"E1_lr{LR_FINAL:.0e}_s{s}" for s in SEEDS]}
B0_RUNS, E1_RUNS = MODELS["B0: XLM-R, Turkish only"], MODELS["E1: XLM-R, HumAID -> Turkish"]
sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")

# 16.1 Main comparison table (mean ± sample SD over seeds)
rows = []
for m, names in MODELS.items():
    for split in ["val", "test"]:
        rs = [load_res(n, split) for n in names]
        ma, mi = [r["macro_f1"] for r in rs], [r["micro_f1"] for r in rs]
        rows.append({"model": m, "split": split, "runs": len(rs),
                     "macro_f1_mean": round(np.mean(ma), 4), "macro_f1_sd": round(sd(ma), 4),
                     "micro_f1_mean": round(np.mean(mi), 4), "micro_f1_sd": round(sd(mi), 4)})
main = pd.DataFrame(rows); main.to_csv(f"{RES}/cp2_main_comparison.csv", index=False)
print(main.to_string(index=False))

# 16.2 Paired B0 vs E1 per seed on TEST and the pre-registered decision rule
pair = pd.DataFrame({"seed": SEEDS,
                     "B0_test_macro_f1": [load_res(n, "test")["macro_f1"] for n in B0_RUNS],
                     "E1_test_macro_f1": [load_res(n, "test")["macro_f1"] for n in E1_RUNS]})
pair["gain"] = (pair.E1_test_macro_f1 - pair.B0_test_macro_f1).round(4)
gain, noise = pair.gain.mean(), max(sd(pair.B0_test_macro_f1), sd(pair.E1_test_macro_f1))
pair.to_csv(f"{RES}/cp2_paired_seeds.csv", index=False); print("\n", pair.to_string(index=False))
print(f"\nMean gain E1 - B0: {gain*100:+.2f} points | largest seed SD: {noise*100:.2f} points")
print("Decision:", "MEANINGFUL improvement (gain >= 2 points and > seed SD)" if gain >= 0.02 and gain > noise
      else "NOT a meaningful improvement -> report as a negative/inconclusive finding")

# 16.3 Per-class test F1 and recall (mean over seeds)
def perclass(names):
    d = pd.concat([pd.read_csv(f"{RES}/{n}_test_perclass.csv") for n in names])
    return d.groupby("label", sort=False)[["precision", "recall", "f1", "support"]].mean()
pc = perclass(B0_RUNS).add_prefix("B0_").join(perclass(E1_RUNS).add_prefix("E1_"))
pc["F1_gain"] = pc.E1_f1 - pc.B0_f1; pc["recall_gain"] = pc.E1_recall - pc.B0_recall
pc = pc.reindex(LABELS).round(3); pc.to_csv(f"{RES}/cp2_perclass_b0_e1.csv"); print("\n", pc[["B0_support", "B0_f1", "E1_f1", "F1_gain", "B0_recall", "E1_recall", "recall_gain"]])

x = np.arange(len(LABELS)); fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(x - 0.2, pc.B0_f1, 0.4, label="B0 (Turkish only)"); ax.bar(x + 0.2, pc.E1_f1, 0.4, label="E1 (HumAID -> Turkish)")
ax.set_xticks(x, [EN.get(l, l) for l in LABELS], rotation=45, ha="right"); ax.set_ylabel("Test F1 (mean of 3 seeds)")
ax.set_ylim(0, 1); ax.legend(); ax.set_title("Per-class test F1: B0 vs E1")
plt.tight_layout(); plt.savefig(f"{RES}/cp2_perclass_f1.png", dpi=200); plt.show()

# 16.4 Learning curves (seed 42) and resources
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for n, lab in [(B0_RUNS[1], "B0"), (E1_RUNS[1], "E1")]:
    h = pd.DataFrame(load_res(n)["history"])
    axs[0].plot(h.epoch, h.val_loss, marker="o", label=lab); axs[1].plot(h.epoch, h.val_macro_f1, marker="o", label=lab)
for a, t in zip(axs, ["Validation loss", "Validation macro-F1 (thr 0.5)"]):
    a.set_title(t + " - seed 42"); a.set_xlabel("Epoch"); a.legend()
plt.tight_layout(); plt.savefig(f"{RES}/cp2_learning_curves_b0_e1.png", dpi=200); plt.show()

res_rows = []
for n in B0_RUNS + E1_RUNS + MODELS["BiGRU + attention"]:
    r = load_res(n)
    res_rows.append({"run": n, "params_M": round(r["n_params"] / 1e6, 2), "epochs_run": r["epochs_run"],
                     "best_epoch": r.get("best_epoch"), "sec_per_epoch": r.get("mean_epoch_time_s"),
                     "train_time_s": r.get("train_time_s"), "peak_gpu_gb": r.get("peak_gpu_mem_gb")})
for s in SEEDS:
    p = f"{RES}/E1src_s{s}_source.json"
    if os.path.exists(p):
        r = json.load(open(p))
        res_rows.append({"run": f"E1src_s{s} (HumAID stage)", "epochs_run": len(r["history"]),
                         "sec_per_epoch": r["mean_epoch_time_s"], "peak_gpu_gb": r["peak_gpu_mem_gb"],
                         "source_dev_macro_f1": round(max(h["val_macro_f1"] for h in r["history"]), 4)})
resources = pd.DataFrame(res_rows); resources.to_csv(f"{RES}/cp2_resources.csv", index=False); print("\n", resources.to_string(index=False))

# ============================================================================
# 16. Error analysis (seed 42, held-out test set)
# ============================================================================
b0n, e1n = f"B0_lr{LR_FINAL:.0e}_s42", f"E1_lr{LR_FINAL:.0e}_s42"
P = {m: (np.load(f"{RES}/{n}_test_probs.npy") >= np.array(load_res(n)["thresholds"])).astype(int)
     for m, n in [("B0", b0n), ("E1", e1n)]}
lab = lambda r: ", ".join(np.array(LABELS)[r == 1]) or "(none)"

# 17.1 Error counts per label (FN = missed need, FP = false alarm)
es = pd.DataFrame({"label": LABELS, "support": Yte.sum(0)})
for m, p in P.items():
    es[f"{m}_FN"] = ((Yte == 1) & (p == 0)).sum(0); es[f"{m}_FP"] = ((Yte == 0) & (p == 1)).sum(0)
es.to_csv(f"{RES}/cp2_error_counts_s42.csv", index=False); print(es.to_string(index=False))

# 17.2 Tweet-level exact match and which model fixes which errors
exact = {m: (p == Yte).all(1) for m, p in P.items()}
print(f"\nExact-match accuracy (all labels right): B0 {exact['B0'].mean():.3f} | E1 {exact['E1'].mean():.3f}")
print(f"Both wrong: {(~exact['B0'] & ~exact['E1']).sum()} | only B0 wrong: {(~exact['B0'] & exact['E1']).sum()} | "
      f"only E1 wrong: {(exact['B0'] & ~exact['E1']).sum()} | both right: {(exact['B0'] & exact['E1']).sum()}")

# 17.3 Confusion pairs: true label missed while another label was wrongly predicted in the same tweet
def confusion_pairs(p):
    M = np.zeros((len(LABELS), len(LABELS)), int)
    for i in range(len(Yte)):
        for a in np.where((Yte[i] == 1) & (p[i] == 0))[0]:
            for b in np.where((Yte[i] == 0) & (p[i] == 1))[0]:
                M[a, b] += 1
    return M
for m in P:
    M = confusion_pairs(P[m]); idx = np.dstack(np.unravel_index(np.argsort(-M.ravel()), M.shape))[0][:8]
    print(f"\n{m} top confusions (true -> predicted instead):")
    for a, b in idx:
        if M[a, b] > 0: print(f"  {EN.get(LABELS[a], LABELS[a])} -> {EN.get(LABELS[b], LABELS[b])}: {M[a, b]}")
M = confusion_pairs(P["E1"]); names = [EN.get(l, l) for l in LABELS]
fig, ax = plt.subplots(figsize=(7, 6)); ax.imshow(M, cmap="Reds")
ax.set_xticks(range(len(names)), names, rotation=60, ha="right"); ax.set_yticks(range(len(names)), names)
ax.set_xlabel("Wrongly predicted label"); ax.set_ylabel("Missed true label")
for i in range(len(names)):
    for j in range(len(names)):
        if M[i, j]: ax.text(j, i, M[i, j], ha="center", va="center", fontsize=7)
ax.set_title("E1 (seed 42) confusion pairs on test"); plt.tight_layout(); plt.savefig(f"{RES}/cp2_confusion_pairs_e1.png", dpi=200); plt.show()

# 17.4 Error rate by subgroup (label cardinality, annotator agreement)
g = pd.DataFrame({"n_labels": np.where(Yte.sum(1) > 1, "2+ labels", "1 label"),
                  "agreement": np.where(te["mean_conf"].values >= 0.999, "full (1.0)", "partial (<1.0)"),
                  "B0_wrong": ~exact["B0"], "E1_wrong": ~exact["E1"]})
for col in ["n_labels", "agreement"]:
    print("\nError rate by", col); print(g.groupby(col)[["B0_wrong", "E1_wrong"]].agg(["mean", "size"]).round(3))

# 17.5 Example failures (masked text; translate them to read) -> CSV for the paper
ex = pd.DataFrame({"row_id": te["row_id"].values, "text": te["text_masked"].values,
                   "true": [lab(r) for r in Yte], "B0_pred": [lab(r) for r in P["B0"]], "E1_pred": [lab(r) for r in P["E1"]],
                   "B0_ok": exact["B0"], "E1_ok": exact["E1"]})
ex[~ex.B0_ok | ~ex.E1_ok].to_csv(f"{RES}/cp2_test_errors_s42.csv", index=False)
pd.set_option("display.max_colwidth", 120)
print("\nSample failures of E1:"); print(ex[~ex.E1_ok].sample(min(8, (~ex.E1_ok).sum()), random_state=0)[["row_id", "text", "true", "E1_pred"]].to_string(index=False))
print("\nFixed by E1 (B0 wrong, E1 right):"); print(ex[~ex.B0_ok & ex.E1_ok].head(4)[["row_id", "text", "true", "B0_pred", "E1_pred"]].to_string(index=False))
print("\nBroken by E1 (B0 right, E1 wrong):"); print(ex[ex.B0_ok & ~ex.E1_ok].head(4)[["row_id", "text", "true", "B0_pred", "E1_pred"]].to_string(index=False))

# ============================================================================
# 17. Inference demonstration with the validation-selected checkpoint, and resource measurement
# ============================================================================
# Final model = whichever of B0/E1 has the higher MEAN VALIDATION macro-F1 (seed-42 checkpoint is used for the demo)
val_mean = {"B0": np.mean([load_res(n)["macro_f1"] for n in B0_RUNS]), "E1": np.mean([load_res(n)["macro_f1"] for n in E1_RUNS])}
FINAL = (B0_RUNS if val_mean["B0"] >= val_mean["E1"] else E1_RUNS)[1]
th_final = np.array(load_res(FINAL)["thresholds"])
print("Validation means:", {k: round(v, 4) for k, v in val_mean.items()}, "-> final checkpoint:", FINAL, ckpt_file(FINAL))
final_model = Classifier(len(LABELS))
final_model.load_state_dict(torch.load(ckpt_file(FINAL), map_location="cpu")); final_model.eval()

def predict_needs(texts, device=DEVICE):
    """Raw tweet(s) -> masking -> tokenizer -> model -> sigmoid -> per-class thresholds -> list of needs."""
    final_model.to(device)
    enc = tok([mask_pii(t) for t in texts], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        p = torch.sigmoid(final_model(enc["input_ids"], enc["attention_mask"])).float().cpu().numpy()
    return [[(EN.get(LABELS[k], LABELS[k]), round(float(p[i, k]), 3)) for k in np.where(p[i] >= th_final)[0]] for i in range(len(texts))]

print("\n=== Held-out TEST tweets ===")
for _, r in te.sample(3, random_state=7).iterrows():
    print(f"row_id {r.row_id}: {r.text_masked[:160]}")
    print("   true:", [EN.get(l, l) for l in r.labels], "\n   predicted:", predict_needs([r.text_masked])[0])
print("\n=== New inputs written for the demo (not in the dataset) ===")
for t in ["Antakya'da enkaz altında ses var, acil vinç ve kurtarma ekibi lazım!",
          "Çadırda kalıyoruz, hava çok soğuk; battaniye ve ısıtıcıya ihtiyacımız var.",
          "Bugün maç saat kaçta başlıyor?"]:
    print(t, "\n   predicted:", predict_needs([t])[0])

# Resource measurements: CPU latency per tweet (batch size 1), checkpoint size
times = []
for t in te["text_masked"].head(50):
    t0 = time.perf_counter(); predict_needs([t], device="cpu"); times.append(time.perf_counter() - t0)
res = {"final_run": FINAL, "cpu_latency_ms_median": round(1000 * float(np.median(times)), 1),
       "cpu_latency_ms_p90": round(1000 * float(np.percentile(times, 90)), 1), "cpu_threads": torch.get_num_threads(),
       "checkpoint_size_gb": round(os.path.getsize(ckpt_file(FINAL)) / 1e9, 2)}
json.dump(res, open(f"{RES}/cp2_inference_resources.json", "w"), indent=2); print("\n", res)

# ============================================================================
# 17b. Low-resource experiment (RQ3): 100 and 500 Turkish training tweets
# ============================================================================
# RQ3 (low-resource setting): B0 vs E1 when only 100 or 500 Turkish training tweets are available.
# Same validation/test sets, budget, learning rate, thresholds and seeds as the main experiment.
import inspect
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
LR_FINAL = json.load(open(f"{RES}/selected_config_v2.json"))["LR_FINAL"]
assert EPOCHS == 10 and "EPOCHS" in inspect.getsource(run_turkish)   # same budget as the main runs
SIZES = [500, 100]

def nested_subsets(sizes, seed=42):
    """Nested, label-stratified subsets of the TRAIN split (100 ⊂ 500), identical for all seeds and both models."""
    idx, out = np.arange(len(tr)), {}
    for n in sorted(sizes, reverse=True):
        mss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=n / len(idx), random_state=seed)
        _, pick = next(mss.split(np.zeros(len(idx)), Ytr[idx]))
        idx = np.sort(idx[pick]); out[n] = idx
    return out

SUB = nested_subsets(SIZES)
for n, ix in SUB.items():
    pd.DataFrame({"row_id": tr["row_id"].values[ix]}).to_csv(f"{RES}/lowres_train_manifest_{n}.csv", index=False)
    print(f"{n} training tweets ->", len(ix), "| positives per label:", dict(zip([EN[l] for l in LABELS], Ytr[ix].sum(0).tolist())))

def run_subset(name, n, seed, init_encoder=None):
    """Turkish fine-tuning on a training subset; thresholds tuned on the full validation set."""
    if done(name):
        return load_res(name)
    ix = SUB[n]; y = Ytr[ix]
    pos = np.maximum(y.sum(0), 1)                                   # avoid division by zero for absent labels
    pw = torch.tensor(np.sqrt((len(y) - pos) / pos), dtype=torch.float32)
    info, vlog = train_model(name, tr["text_masked"].iloc[ix], y, va["text_masked"], Yva, len(LABELS), lr=LR_FINAL,
                             seed=seed, init_encoder=init_encoder, pos_weight=pw, epochs=EPOCHS, patience=PATIENCE)
    vprob = torch.sigmoid(vlog).numpy(); th = tune_thresholds(Yva, vprob)
    summ, per = evaluate(Yva, vprob, th)
    save_result(name, "val", summ, per, th, {**info, "n_train": int(len(ix))})
    print(f"[{name}] VAL:", summ)
    return load_res(name)

def drop_local(name):
    p = f"{LOCAL_CKPT}/{name}.pt"
    if os.path.exists(p):
        os.remove(p)

for seed in SEEDS:
    names = [f"LR{n}_{m}_s{seed}" for n in SIZES for m in ["B0", "E1"]]
    if all(done(x, "test") for x in names):
        print("seed", seed, "already finished"); continue
    enc = None
    for n in SIZES:
        b, e = f"LR{n}_B0_s{seed}", f"LR{n}_E1_s{seed}"
        if not done(b, "test"):
            run_subset(b, n, seed); test_once(b); drop_local(b)
        if not done(e, "test"):
            if not done(e):
                enc = enc or source_stage(seed)                     # English HumAID stage, reused for both sizes
            run_subset(e, n, seed, init_encoder=enc); test_once(e); drop_local(e)
    if enc and os.path.exists(enc):
        os.remove(enc)

# ============================================================================
# 17c. Low-resource results
# ============================================================================
# RQ3 results: does the English stage help when Turkish training data are scarce?
import matplotlib.pyplot as plt
rows, gains = [], []
for n in SIZES + ["full"]:
    for m in ["B0", "E1"]:
        names = [f"LR{n}_{m}_s{s}" for s in SEEDS] if n != "full" else [f"{m}_lr{LR_FINAL:.0e}_s{s}" for s in SEEDS]
        t = [load_res(x, "test")["macro_f1"] for x in names]; v = [load_res(x)["macro_f1"] for x in names]
        mi = [load_res(x, "test")["micro_f1"] for x in names]
        rows.append({"train_tweets": len(tr) if n == "full" else n, "model": m, "val_macro_f1": round(float(np.mean(v)), 4),
                     "test_macro_f1": round(float(np.mean(t)), 4), "test_macro_f1_sd": round(float(np.std(t, ddof=1)), 4),
                     "test_micro_f1": round(float(np.mean(mi)), 4)})
        if m == "E1":
            b0 = [load_res(x.replace("E1", "B0"), "test")["macro_f1"] for x in names]
            gains.append({"train_tweets": len(tr) if n == "full" else n, **{f"gain_s{s}": round(e - b, 4) for s, e, b in zip(SEEDS, t, b0)},
                          "mean_gain": round(float(np.mean(np.array(t) - np.array(b0))), 4)})
low, gain = pd.DataFrame(rows), pd.DataFrame(gains)
low.to_csv(f"{RES}/lowres_summary.csv", index=False); gain.to_csv(f"{RES}/lowres_gains.csv", index=False)
print(low.to_string(index=False)); print("\nE1 - B0 test macro-F1 per seed:"); print(gain.to_string(index=False))

fig, ax = plt.subplots(figsize=(6.5, 4))
for m, c, mk in [("B0", "#1f4e79", "o"), ("E1", "#c0504d", "s")]:
    d = low[low.model == m]
    ax.errorbar(d.train_tweets, d.test_macro_f1, yerr=d.test_macro_f1_sd, marker=mk, color=c, capsize=4,
                label="B0 (Turkish only)" if m == "B0" else "E1 (HumAID → Turkish)")
ax.set_xscale("log"); ax.set_xticks([100, 500, len(tr)], ["100", "500", f"{len(tr):,}"])
ax.set_xlabel("Turkish training tweets (log scale)"); ax.set_ylabel("Test macro-F1 (mean ± SD, 3 seeds)")
ax.set_title("Low-resource setting: B0 vs E1"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{RES}/lowres_curve.png", dpi=200); plt.show()

# ============================================================================
# 18. TensorBoard logs
# ============================================================================
# %load_ext tensorboard
# %tensorboard --logdir {ROOT}/runs

# ============================================================================
# 19. Export: requirements and results bundle (no tweets, no model weights)
# ============================================================================
import shutil, glob, zipfile
reqs = [f"torch=={torch.__version__.split('+')[0]}", f"transformers=={transformers.__version__}",
        f"datasets=={datasets.__version__}", f"scikit-learn=={sklearn.__version__}", f"pandas=={pandas.__version__}",
        f"numpy=={numpy.__version__}", f"matplotlib=={matplotlib.__version__}", "iterative-stratification==0.1.9", "tensorboard"]
open(f"{ROOT}/requirements.txt", "w").write("\n".join(reqs) + "\n")
out = "/content/NLP_results_bundle.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f"{RES}/*"):
        if not p.endswith(".npy"):
            z.write(p, f"results/{os.path.basename(p)}")
    for p in glob.glob(f"{RES}/*_test_probs.npy"):
        z.write(p, f"results/{os.path.basename(p)}")
    for f in ["split_manifest_v1.csv", "label_config_v1.json", "humaid_subset20k_manifest.csv"]:
        if os.path.exists(f"{DATA}/{f}"): z.write(f"{DATA}/{f}", f"data/{f}")
    for p in glob.glob(f"{ROOT}/runs/**/*", recursive=True):
        if os.path.isfile(p): z.write(p, "runs/" + os.path.relpath(p, f"{ROOT}/runs"))
    z.write(f"{ROOT}/requirements.txt", "requirements.txt")
shutil.copy(out, f"{ROOT}/NLP_results_bundle.zip")
print("Bundle:", round(os.path.getsize(out) / 1e6, 1), "MB  | checkpoints in", f"{ROOT}/checkpoints:", os.listdir(f"{ROOT}/checkpoints"))
from google.colab import files
files.download(out)
