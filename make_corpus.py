#!/usr/bin/env python3
"""
make_corpus.py -- build an ODDLY SPECIFIC training corpus of ONLY
1990s East Coast boom-bap hip-hop lyrics, carved out of a big public
lyrics dataset. Nothing else gets in: no pop, no rock, no R&B, no West
Coast, no modern trap -- just the artists you whitelist below.

WHY A SCRIPT INSTEAD OF A READY-MADE FILE OF LYRICS:
Song lyrics are copyrighted, so the lyric text has to come from a dataset
YOU download. This script reads that dataset on your machine and keeps only
your subset, writing it to input.txt. It never fetches lyrics itself.

SETUP (one time):
    python -m pip install pandas
    (pandas pulls numpy, which the training also benefits from)

USAGE:
    1. Download a lyrics dataset that has artist + genre columns, e.g. the
       Kaggle "Genius Song Lyrics" CSV (file is usually song_lyrics.csv).
    2. Put this script in the same folder as that CSV (your nanogpt folder).
    3. Run:  python make_corpus.py
    4. It writes input.txt and prints how many songs it kept per artist.

Then: point gpt.py at input.txt, delete the old model (del model.pt), retrain.

If your dataset uses different column names, edit the COL_* settings below.
"""

import os
import re
import sys
import unicodedata
import pandas as pd

# ------------------------------- CONFIG -------------------------------
CSV_PATH  = "song_lyrics.csv"   # the dataset you downloaded
OUT_PATH  = "input.txt"         # the corpus this script produces
CHUNKSIZE = 100_000             # rows read at a time (keeps RAM low on a ThinkPad)

# Column names in the Genius Song Lyrics CSV. Change these if yours differ.
COL_ARTIST = "artist"
COL_LYRICS = "lyrics"
COL_TAG    = "tag"       # genre tag: rap / pop / rock / rb / misc
COL_LANG   = "language"  # 'en' for English
COL_YEAR   = "year"

REQUIRE_RAP_TAG          = True          # keep only rows tagged rap / hip-hop
ENGLISH_ONLY             = True          # keep only English lyrics
YEAR_MIN, YEAR_MAX       = 1988, 2005    # the boom-bap era (set either to None to ignore)
ONLY_WHITELISTED_ARTISTS = True          # <-- THIS is what stops genre pollution
MIN_LYRIC_CHARS          = 100           # skip empty / fragment rows

# --------------------- YOUR ODDLY-SPECIFIC ROSTER ---------------------
# canonical name : [aliases as they might appear in the "artist" column]
ARTISTS = {
    "Nas": ["nas", "nasty nas", "nas escobar"],
    "The Notorious B.I.G.": ["notorious big", "notorious b i g", "biggie", "biggie smalls"],
    "Mobb Deep": ["mobb deep"],
    "Prodigy": ["prodigy"],
    "Havoc": ["havoc"],
    "Wu-Tang Clan": ["wu tang clan"],
    "GZA": ["gza", "the genius"],
    "Raekwon": ["raekwon", "raekwon the chef"],
    "Ghostface Killah": ["ghostface killah", "ghostface"],
    "Method Man": ["method man"],
    "Ol' Dirty Bastard": ["ol dirty bastard", "odb"],
    "Inspectah Deck": ["inspectah deck"],
    "Gang Starr": ["gang starr", "gangstarr"],
    "Guru": ["guru"],
    "Big L": ["big l"],
    "Big Daddy Kane": ["big daddy kane"],
    "Rakim": ["rakim"],
    "Eric B. & Rakim": ["eric b rakim", "eric b and rakim"],
    "Boogie Down Productions": ["boogie down productions"],
    "KRS-One": ["krs one"],
    "A Tribe Called Quest": ["a tribe called quest", "tribe called quest"],
    "De La Soul": ["de la soul"],
    "Pete Rock & CL Smooth": ["pete rock cl smooth", "pete rock and cl smooth", "pete rock c l smooth"],
    "Black Moon": ["black moon"],
    "Smif-N-Wessun": ["smif n wessun"],
    "O.C.": ["o c"],
    "Pharoahe Monch": ["pharoahe monch"],
    "Organized Konfusion": ["organized konfusion"],
    "Masta Ace": ["masta ace", "masta ace incorporated"],
    "Craig Mack": ["craig mack"],
    "EPMD": ["epmd"],
    "Redman": ["redman"],
    "Onyx": ["onyx"],
    "M.O.P.": ["m o p"],
    "Jeru the Damaja": ["jeru the damaja", "jeru"],
    "Kool G Rap": ["kool g rap", "kool g rap and dj polo"],
    "Jay-Z": ["jay z"],           # year filter keeps this to his 90s output
    "Slick Rick": ["slick rick"],
    "Showbiz & A.G.": ["showbiz ag", "show and ag"],
    "Diamond D": ["diamond d"],
}

# ------------------------------- helpers -------------------------------
def norm(s):
    """lowercase, strip accents/punctuation, collapse spaces -> for matching."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# build a fast lookup: normalized alias -> canonical name
ALIAS2CANON = {}
for _canon, _aliases in ARTISTS.items():
    ALIAS2CANON[norm(_canon)] = _canon
    for _a in _aliases:
        ALIAS2CANON[norm(_a)] = _canon

# aliases short enough to cause false positives get exact-match only
_LOOSE_ALIASES = {a: c for a, c in ALIAS2CANON.items() if len(a) >= 4}

def match_artist(raw):
    """return canonical name if this row's artist is on the roster, else None."""
    n = norm(raw)
    if n in ALIAS2CANON:                       # exact hit
        return ALIAS2CANON[n]
    for alias, canon in _LOOSE_ALIASES.items():  # e.g. "Nas & AZ" still catches
        if re.search(rf"\b{re.escape(alias)}\b", n):
            return canon
    return None

# characters Genius data commonly uses that have a clean ASCII equivalent.
# transliterate these first, THEN drop whatever non-ASCII is left. This shrinks
# the char-level vocab from ~200 down to the basic printable set, which makes the
# model's job much easier (fewer, more frequent tokens).
_ASCII_MAP = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'",   # curly single quotes
    "“": '"', "”": '"', "„": '"', "‟": '"',   # curly double quotes
    "′": "'", "″": '"',                                    # prime / double prime
    "–": "-", "—": "-", "‒": "-", "―": "-",   # en/em/figure/horizontal dashes
    "‐": "-", "‑": "-",                                    # hyphen / non-breaking hyphen
    "…": "...",                                                  # horizontal ellipsis
    " ": " ", " ": " ", " ": " ", " ": " ",   # non-breaking / thin spaces
    "•": "*",                                                    # bullet
}
_ASCII_TABLE = {ord(k): v for k, v in _ASCII_MAP.items()}

def to_ascii(text):
    """transliterate common curly quotes/dashes to straight ASCII, then drop
    any remaining non-ASCII characters entirely (keeps \\n and \\t)."""
    t = str(text).translate(_ASCII_TABLE)
    # collapse any exotic Unicode spaces (NBSP, thin space, etc.) to a plain space
    # so words don't get glued together when we drop non-ASCII below.
    t = "".join(" " if unicodedata.category(c) == "Zs" else c for c in t)
    # keep printable ASCII plus newline/tab; drop everything else (emoji, accents, etc.)
    return "".join(c for c in t if c == "\n" or c == "\t" or 32 <= ord(c) < 127)

def clean_lyrics(text):
    """strip Genius formatting junk down to plain lyric lines."""
    t = to_ascii(text)
    # drop the "N ContributorsSong Title Lyrics" prefix Genius data often has
    t = re.sub(r"^\s*\d*\s*Contributors.*?Lyrics", "", t, flags=re.S | re.I)
    # drop [Verse], [Chorus], [Intro: X], [Hook], etc.
    t = re.sub(r"\[.*?\]", "", t)
    # drop trailing embed / view-count junk
    t = re.sub(r"\d*\s*Embed\s*$", "", t, flags=re.I)
    t = re.sub(r"You might also like", "", t, flags=re.I)
    t = re.sub(r"See .*?LiveGet tickets.*?$", "", t, flags=re.I | re.M)
    # tidy whitespace
    t = t.replace("\r", "")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

# -------------------------------- main --------------------------------
def main():
    if not os.path.exists(CSV_PATH):
        sys.exit(f"Dataset not found: {CSV_PATH}\n"
                 f"Download a lyrics dataset first, or edit CSV_PATH at the top.")

    counts = {}
    kept_songs = 0
    total_chars = 0

    with open(OUT_PATH, "w", encoding="utf-8") as out:
        reader = pd.read_csv(CSV_PATH, chunksize=CHUNKSIZE, on_bad_lines="skip")
        for i, chunk in enumerate(reader):
            if REQUIRE_RAP_TAG and COL_TAG in chunk.columns:
                chunk = chunk[chunk[COL_TAG].astype(str).str.lower()
                              .isin(["rap", "hip hop", "hip-hop"])]
            if ENGLISH_ONLY and COL_LANG in chunk.columns:
                chunk = chunk[chunk[COL_LANG].astype(str).str.lower().str.startswith("en")]
            if (YEAR_MIN or YEAR_MAX) and COL_YEAR in chunk.columns:
                yr = pd.to_numeric(chunk[COL_YEAR], errors="coerce")
                if YEAR_MIN is not None:
                    chunk = chunk[yr >= YEAR_MIN]
                if YEAR_MAX is not None:
                    chunk = chunk[yr <= YEAR_MAX]

            for _, row in chunk.iterrows():
                canon = match_artist(row[COL_ARTIST])
                if ONLY_WHITELISTED_ARTISTS and canon is None:
                    continue
                lyr = clean_lyrics(row[COL_LYRICS])
                if len(lyr) < MIN_LYRIC_CHARS:
                    continue
                out.write(lyr + "\n\n")          # blank line separates songs
                key = canon or "other"
                counts[key] = counts.get(key, 0) + 1
                total_chars += len(lyr)
                kept_songs += 1

            print(f"  ...scanned chunk {i + 1}, kept {kept_songs} songs so far", flush=True)

    print("\n=== corpus built ===")
    print(f"file : {OUT_PATH}")
    print(f"songs: {kept_songs}")
    print(f"size : {total_chars / 1_000_000:.2f} MB of lyrics")
    print("\nper-artist song counts:")
    for a, c in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {c:4d}  {a}")

    if total_chars < 500_000:
        print("\nNOTE: under ~0.5 MB is small -- expect heavy memorization.")
        print("Widen the net: add artists to ARTISTS, or loosen YEAR_MIN/YEAR_MAX.")

if __name__ == "__main__":
    main()
