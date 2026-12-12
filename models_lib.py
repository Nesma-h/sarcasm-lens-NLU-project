"""Inference helpers for the Arabic sarcasm project.

Everything here mirrors the notebooks, so the app gives the same answers as your experiments:
- cleaning functions come from 02_preprocessing
- HybridNet and the tokenizer come from 03_baselines
- MARBERTv2 loading and the light cleaning come from 04_marbertv2_colab
"""
import json
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------- cleaning (02_preprocessing)
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
RT_RE = re.compile(r"^\s*(?:RT\b|Retweeted\b)\s*:?", flags=re.IGNORECASE)
EMPTY_PAREN = re.compile(r"\(\s*\)")
HASHTAG_RE = re.compile(r"#(\S+)")
INVISIBLE = re.compile(r"[\u200b\u200c\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
TASHKEEL = re.compile(r"[\u0617-\u061A\u064B-\u0652]")
TATWEEL = "\u0640"
REPEATS = re.compile(r"(.)\1{2,}")
SPACES = re.compile(r"\s+")


def _basic_cleanup(text):
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = RT_RE.sub(" ", text)
    text = EMPTY_PAREN.sub(" ", text)
    text = HASHTAG_RE.sub(lambda m: " " + m.group(1).replace("_", " ") + " ", text)
    return INVISIBLE.sub("", text)


def clean_light(text):
    """For MARBERTv2: letters stay as typed."""
    return SPACES.sub(" ", _basic_cleanup(str(text))).strip()


def clean_full(text, collapse_repeats=True):
    """For the BiLSTM + TF-IDF model: full Arabic normalization."""
    text = unicodedata.normalize("NFKC", str(text))
    text = _basic_cleanup(text)
    text = TASHKEEL.sub("", text)
    text = text.replace(TATWEEL, "")
    text = re.sub("[إأآ]", "ا", text)
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")
    if collapse_repeats:
        text = REPEATS.sub(r"\1\1", text)
    return SPACES.sub(" ", text).strip()


# ---------------------------------------------------------------- BiLSTM (03_baselines)
TOKEN = re.compile(r"\w+|[^\w\s]")


def tokenize(s):
    return TOKEN.findall(s)


class HybridNet(nn.Module):
    def __init__(self, vocab_size, tf_dim=0, emb_dim=100, hidden=64, tf_hidden=32, dropout=0.5):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.tf = nn.Sequential(nn.Dropout(dropout), nn.Linear(tf_dim, tf_hidden), nn.ReLU()) if tf_dim > 0 else None
        self.out = nn.Linear(4 * hidden + (tf_hidden if tf_dim > 0 else 0), 1)

    def forward(self, x, lens, t=None):
        e = self.drop(self.emb(x))
        packed = nn.utils.rnn.pack_padded_sequence(e, lens.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.size(1))
        mask = (x != 0).unsqueeze(-1)
        mx = h.masked_fill(~mask, -1e9).max(dim=1).values
        mean = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        feats = torch.cat([mx, mean], dim=1)
        if self.tf is not None:
            feats = torch.cat([feats, self.tf(t)], dim=1)
        return self.out(self.drop(feats)).squeeze(-1)


class BiLSTMEnsemble:
    """The 3-seed BiLSTM + TF-IDF ensemble, averaged and cut at the validation threshold."""

    def __init__(self, folder):
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.stoi = {w: i for i, w in enumerate(meta["itos"])}
        self.threshold = float(meta["thr"])
        self.max_len = int(meta["max_len"])
        self.tfidf = joblib.load(folder / "tfidf.joblib")
        self.nets = []
        for path in sorted(folder.glob("seed*.pt")):
            net = HybridNet(len(meta["itos"]), meta["tf_dim"], meta["emb_dim"], meta["hidden"],
                            meta["tf_hidden"], meta["dropout"])
            net.load_state_dict(torch.load(path, map_location="cpu"))
            self.nets.append(net.eval())
        if not self.nets:
            raise FileNotFoundError(f"no seed*.pt files in {folder}")

    @torch.no_grad()
    def predict(self, text):
        t = clean_full(text)
        ids = [self.stoi.get(w, 1) for w in tokenize(t)][: self.max_len] or [1]
        x = torch.zeros((1, self.max_len), dtype=torch.long)
        x[0, : len(ids)] = torch.tensor(ids)
        lens = torch.tensor([len(ids)])
        tf = torch.from_numpy(self.tfidf.transform([t]).toarray().astype(np.float32))
        prob = float(np.mean([torch.sigmoid(n(x, lens, tf)).item() for n in self.nets]))
        return prob, int(prob >= self.threshold)


# ---------------------------------------------------------------- MARBERTv2 (04_marbertv2_colab)
class Marbert:
    """Fine-tuned MARBERTv2. `path` is a local folder or a Hugging Face repo id."""

    threshold = 0.5

    def __init__(self, path, max_len=128):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.max_len = max_len
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    @torch.no_grad()
    def predict(self, text):
        enc = self.tok(clean_light(text), truncation=True, max_length=self.max_len, return_tensors="pt")
        p = torch.softmax(self.model(**enc).logits, dim=-1)[0]
        return float(p[1]), int(p.argmax())
