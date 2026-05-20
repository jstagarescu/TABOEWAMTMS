#!/usr/bin/env python3

import json
import re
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
OUT_DIR.mkdir(parents=True, exist_ok=True)

ARTISTS = ["bladee", "ecco2k"]
DIMS    = ["valence", "arousal", "dominance", "concreteness"]


def load_warriner() -> pd.DataFrame:
    df = pd.read_csv(NORMS_DIR / "warriner_vad.csv")
    word_col = "Word" if "Word" in df.columns else df.columns[1]
    df = df.set_index(word_col)
    df.index = df.index.str.lower().str.strip()
    df = df[~df.index.duplicated(keep="first")]
    return df[["V.Mean.Sum", "A.Mean.Sum", "D.Mean.Sum"]].rename(columns={
        "V.Mean.Sum": "valence",
        "A.Mean.Sum": "arousal",
        "D.Mean.Sum": "dominance",
    })


def load_brysbaert() -> pd.DataFrame:
    df = pd.read_excel(NORMS_DIR / "brysbaert_concreteness.xlsx")
    df.columns = df.columns.str.strip()
    df["Word"] = df["Word"].astype(str).str.lower().str.strip()
    df = df.set_index("Word")
    df = df[~df.index.duplicated(keep="first")]
    return df[["Conc.M"]].rename(columns={"Conc.M": "concreteness"})

_lemmatizer = WordNetLemmatizer()
_token_re   = re.compile(r"[a-z]+")


def tokenize(text: str) -> list[str]:
    tokens = _token_re.findall(text.lower())
    lemmas = [_lemmatizer.lemmatize(t) for t in tokens if len(t) > 2]
    return lemmas




def score(tokens: list[str], vad: pd.DataFrame, conc: pd.DataFrame) -> dict:
    vad_hits  = vad.reindex(tokens).dropna()
    conc_hits = conc.reindex(tokens).dropna()
    return {
        "valence":      vad_hits["valence"].mean()       if len(vad_hits)  else np.nan,
        "arousal":      vad_hits["arousal"].mean()       if len(vad_hits)  else np.nan,
        "dominance":    vad_hits["dominance"].mean()     if len(vad_hits)  else np.nan,
        "concreteness": conc_hits["concreteness"].mean() if len(conc_hits) else np.nan,
        "n_tokens":     len(tokens),
        "vad_hits":     len(vad_hits),
        "conc_hits":    len(conc_hits),
    }



def process_artist(name: str, vad: pd.DataFrame, conc: pd.DataFrame) -> pd.DataFrame:
    data = json.loads((LYRICS_DIR / f"{name}.json").read_text())
    rows = []
    for song in data.get("songs", []):
        lyrics = song.get("lyrics", "") or ""
        if len(lyrics) < 50:
            continue

        raw_album = song.get("album")
        if isinstance(raw_album, dict):
            album = raw_album.get("name") or "Single/Feature"
        else:
            album = "Single/Feature"
      
        album = re.sub(r"^.+\s[–—]\s", "", album).strip() or "Single/Feature"

        tokens = tokenize(lyrics)
        if len(tokens) < 20:
            continue

        rows.append({
            "artist": name,
            "title":  song.get("title", ""),
            "album":  album,
            **score(tokens, vad, conc),
        })

    return pd.DataFrame(rows)



def main() -> None:
    print("Loading norms…")
    vad  = load_warriner()
    conc = load_brysbaert()
    print(f"  VAD: {len(vad):,} entries | Concreteness: {len(conc):,} entries")

    dfs = []
    for artist in ARTISTS:
        path = LYRICS_DIR / f"{artist}.json"
        if not path.exists():
            print(f"WARNING: {path} not found — run 01_fetch_lyrics.py first.")
            continue
        print(f"Processing {artist}…")
        df = process_artist(artist, vad, conc)
        dfs.append(df)
        total = df["n_tokens"].sum()
        print(f"  {len(df)} songs | {total:,} tokens "
              f"| VAD coverage {df['vad_hits'].sum()/total:.1%} "
              f"| Conc coverage {df['conc_hits'].sum()/total:.1%}")

    if not dfs:
        print("No data. Run 01_fetch_lyrics.py and 02_download_norms.py first.")
        return

    songs = pd.concat(dfs, ignore_index=True)
    songs.to_csv(OUT_DIR / "songs.csv", index=False)

    artist_profiles = songs.groupby("artist")[DIMS].mean().round(4)
    artist_profiles.to_csv(OUT_DIR / "artist_profiles.csv")
    print("\nArtist profiles (mean of song means):")
    print(artist_profiles.to_string())

    bladee   = songs[songs["artist"] == "bladee"]
    counts   = bladee.groupby("album").size()
    valid    = counts[counts >= 3].index
    album_df = bladee[bladee["album"].isin(valid)].groupby("album")[DIMS].mean().round(4)
    album_df.to_csv(OUT_DIR / "bladee_album_profiles.csv")

    print(f"\nBladee albums ({len(album_df)} with ≥3 songs):")
    print(album_df.to_string())
    print(f"\nProfiles saved → {OUT_DIR}/")


if __name__ == "__main__":
    main()
