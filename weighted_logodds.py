#!/usr/bin/env python3
"""
Vocabulary is restricted to word types that
  (a) appear ≥ MIN_COUNT times combined across both corpora, and
  (b) have entries in both the Warriner VAD norms and the Brysbaert
      concreteness norms (so no NaN values appear in the output).

The log-odds formula follows Monroe et al. eq. 17 without the Dirichlet
prior (i.e. using observed counts directly):

    δ_w  = log(y1_w / (n1 - y1_w)) − log(y2_w / (n2 - y2_w))
    σ²_w = 1/y1_w + 1/(n1 - y1_w) + 1/y2_w + 1/(n2 - y2_w)
    z_w  = δ_w / √σ²_w

Words that appear in only one corpus can be included: a Jeffreys prior
(+0.5) is added to each count to avoid log(0) while keeping the
smoothing negligible relative to the observed counts.
"""

import json
import re
from collections import Counter
from pathlib import Path

import nltk
nltk.data.path.insert(0, str(Path(__file__).resolve().parents[1] / "data/nltk_data"))
import numpy as np
import pandas as pd
from nltk.stem import WordNetLemmatizer

for _pkg in ("wordnet", "omw-1.4"):
    nltk.download(_pkg, quiet=True)

DATA_DIR   = Path("data")
LYRICS_DIR = DATA_DIR / "lyrics"
NORMS_DIR  = DATA_DIR / "norms"
OUT_DIR    = DATA_DIR / "profiles"

MIN_COUNT = 4   

_lemmatizer = WordNetLemmatizer()
_token_re   = re.compile(r"[a-z]+")


def tokenize(text: str) -> list[str]:
    tokens = _token_re.findall(text.lower())
    return [_lemmatizer.lemmatize(t) for t in tokens if len(t) > 2]


def corpus_counts(artist: str) -> Counter:
    data = json.loads((LYRICS_DIR / f"{artist}.json").read_text())
    counts: Counter = Counter()
    for song in data.get("songs", []):
        lyrics = song.get("lyrics", "") or ""
        if len(lyrics) < 50:
            continue
        tokens = tokenize(lyrics)
        if len(tokens) < 20:
            continue
        counts.update(tokens)
    return counts


def load_norms() -> pd.DataFrame:
    vad = pd.read_csv(NORMS_DIR / "warriner_vad.csv")
    word_col = "Word" if "Word" in vad.columns else vad.columns[1]
    vad = vad.set_index(word_col)
    vad.index = vad.index.str.lower().str.strip()
    vad = vad[~vad.index.duplicated(keep="first")]
    vad = vad[["V.Mean.Sum", "A.Mean.Sum", "D.Mean.Sum"]].rename(columns={
        "V.Mean.Sum": "valence",
        "A.Mean.Sum": "arousal",
        "D.Mean.Sum": "dominance",
    })

    conc = pd.read_excel(NORMS_DIR / "brysbaert_concreteness.xlsx")
    conc.columns = conc.columns.str.strip()
    conc["Word"] = conc["Word"].astype(str).str.lower().str.strip()
    conc = conc.set_index("Word")
    conc = conc[~conc.index.duplicated(keep="first")]
    conc = conc[["Conc.M"]].rename(columns={"Conc.M": "concreteness"})

    return vad.join(conc, how="inner")   
def weighted_log_odds(
    counts1: Counter,
    counts2: Counter,
    norm_index: pd.Index,
    min_count: int = MIN_COUNT,
) -> pd.DataFrame:
    n1 = float(sum(counts1.values()))
    n2 = float(sum(counts2.values()))

    all_words = set(counts1) | set(counts2)
    vocab = [
        w for w in all_words
        if counts1[w] + counts2[w] >= min_count and w in norm_index
    ]

    y1 = np.array([counts1[w] for w in vocab], dtype=float)
    y2 = np.array([counts2[w] for w in vocab], dtype=float)


    y1s = y1 + 0.5
    y2s = y2 + 0.5
    n1s = n1 + 1.0
    n2s = n2 + 1.0

    log_odds = (np.log(y1s) - np.log(n1s - y1s)) - \
               (np.log(y2s) - np.log(n2s - y2s))

    variance = 1/y1s + 1/(n1s - y1s) + 1/y2s + 1/(n2s - y2s)

    z = log_odds / np.sqrt(variance)

    return pd.DataFrame({
        "word":          vocab,
        "z":             z,
        "count_bladee":  y1.astype(int),
        "count_ecco2k":  y2.astype(int),
    }).sort_values("z", ascending=False).reset_index(drop=True)


def main() -> None:
    print("Loading norms…")
    norms = load_norms()
    print(f"  {len(norms):,} words in both VAD and concreteness norms")

    print("Building corpus counts…")
    counts_bladee = corpus_counts("bladee")
    counts_ecco2k = corpus_counts("ecco2k")
    print(f"  Bladee: {sum(counts_bladee.values()):,} tokens "
          f"| {len(counts_bladee):,} types")
    print(f"  Ecco2k: {sum(counts_ecco2k.values()):,} tokens "
          f"| {len(counts_ecco2k):,} types")

    print(f"Computing log-odds z-scores (min combined count = {MIN_COUNT})…")
    results = weighted_log_odds(counts_bladee, counts_ecco2k, norms.index)
    print(f"  {len(results):,} word types retained")

    results = results.join(norms, on="word").round(4)

    out_path = OUT_DIR / "distinctive_vocab.csv"
    results.to_csv(out_path, index=False)

    print(f"\nTop 15 Bladee-distinctive:")
    print(results.head(15)[["word", "z", "count_bladee", "count_ecco2k"]].to_string(index=False))
    print(f"\nTop 15 Ecco2k-distinctive:")
    print(results.tail(15)[["word", "z", "count_bladee", "count_ecco2k"]].to_string(index=False))
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
