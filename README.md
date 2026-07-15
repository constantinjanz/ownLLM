# ownLLM — a GPT built from scratch, one stage at a time

A small language model written **from scratch in PyTorch**, following Andrej
Karpathy's nanoGPT approach. Every mechanism — embeddings, self-attention,
transformer blocks, training loop, sampling — is spelled out with plain
`torch` primitives. **No pre-made GPT / transformer / nanoGPT library is
imported.** The end result trains on a corpus of 1990s East-Coast boom-bap rap
lyrics and generates new lyrics, served through a tiny local web app.

> **Note on data & weights:** the training corpus is copyrighted song lyrics and
> the trained checkpoints are large, so neither is committed to this repo (see
> [`.gitignore`](.gitignore)). You build the corpus and train the model yourself
> with the scripts below — it's the whole point.

---

## The build, in stages

The project is deliberately structured as a ladder from the dumbest possible
model to a real GPT, so each new idea is easy to see in isolation.

| Stage | File | What it adds |
|------|------|--------------|
| **1 — Bigram** | [`bigram.py`](bigram.py) | The simplest neural LM: predicts the next character from *only* the current one. No context, no attention. |
| **2 — Char GPT** | [`gpt_char.py`](gpt_char.py) | A real transformer (stacked attention blocks) over a **character** vocabulary. Every position can attend to all earlier ones. |
| **3 — BPE GPT** | [`gpt.py`](gpt.py) | The same transformer, but over **byte-level BPE subword tokens** (vocab 4096) instead of characters — fewer tokens, longer effective context. This is the main model. |

Supporting scripts:

| File | Role |
|------|------|
| [`make_corpus.py`](make_corpus.py) | Carves a focused training corpus (`input.txt`) out of a big public lyrics dataset — keeps only whitelisted artists. Never fetches lyrics itself. |
| [`train_tokenizer.py`](train_tokenizer.py) | Trains the byte-level BPE tokenizer on `input.txt`, saving `tokenizer.json`. |
| [`rap.py`](rap.py) | Standalone **inference** for the trained BPE model — CLI + interactive mode. Never trains, never writes weights. |
| [`rap_app.py`](rap_app.py) | A local **web UI** (Gradio) wrapping `rap.py`. Offline-only, binds to `127.0.0.1`. |
| [`start_rap.bat`](start_rap.bat) | Windows convenience launcher — double-click to start the web app and open the browser. |
| [`time_50.py`](time_50.py) | Small benchmark/timing helper for training throughput. |

---

## Setup

Requires **Python 3.9+**.

```bash
python -m pip install -r requirements.txt
```

`torch` and `tokenizers` are enough for the models themselves; `pandas` is only
needed to build the corpus, and `gradio` only for the web app.

---

## Quickstart

### Option A — just watch it learn (no dataset needed)

`bigram.py` and `gpt_char.py` **auto-download a small public dataset** (tiny
Shakespeare) if `input.txt` is missing, so you can run them immediately:

```bash
python bigram.py      # Stage 1: trains, then prints a sample
python gpt_char.py    # Stage 2: trains a char-level transformer, then samples
```

### Option B — skip training, download the trained model

A pre-trained checkpoint is attached to the
[latest release](https://github.com/constantinjanz/ownLLM/releases/latest).
Download `model.pt` and `tokenizer.json` into this folder, then jump straight to
[generating lyrics](#generating-lyrics-from-a-trained-model) — no dataset or
training required.

### Option C — the full rap-lyrics model, trained yourself

1. **Get a lyrics dataset** with `artist` + `genre` columns — e.g. the Kaggle
   "Genius Song Lyrics" CSV (`song_lyrics.csv`). Place it in this folder.
2. **Build the corpus** (writes `input.txt`; edit the artist whitelist inside if
   you like):
   ```bash
   python make_corpus.py
   ```
3. **Train the tokenizer** (writes `tokenizer.json`):
   ```bash
   python train_tokenizer.py
   ```
4. **Train the model** (writes `model.pt`, then prints a sample):
   ```bash
   python gpt.py
   ```
   On later runs `gpt.py` finds `model.pt` and **skips straight to generation**.
   To force a retrain, delete `model.pt` (`del model.pt` on Windows,
   `rm model.pt` elsewhere) and run again.

---

## Generating lyrics from a trained model

Command line ([`rap.py`](rap.py)):

```bash
python rap.py                                             # one sample from a newline
python rap.py --prompt "Yo" --temperature 0.9 --top_k 100 --samples 2
python rap.py --interactive                               # type a line, get a continuation
```

Key knobs:
- `--temperature` — randomness. `<1` safer/repetitive, `1.0` raw, `>1` wilder.
- `--top_k` — sample only from the *k* most likely tokens (`0` = whole vocab).
- `--tokens` — how many tokens to generate.

Web UI ([`rap_app.py`](rap_app.py)):

```bash
python rap_app.py           # then open http://127.0.0.1:7860
```
(or double-click `start_rap.bat` on Windows). Every generation is appended to
`lyrics_history.txt`.

---

## Scaling the model

The hyperparameters live in a clearly-marked block at the top of `gpt.py`.
Bigger/smarter (but slower, more RAM): raise `n_embd` (width), `n_layer`
(depth), `n_head` (attention heads — `n_embd` must stay divisible by it),
`block_size` (context length), and `max_iters` (train longer). Lower those same
knobs for quick experiments on a weak CPU. The defaults are CPU-friendly
(`n_embd=256, n_layer=6, n_head=8, block_size=128`).

---

## Repo layout

Committed: the source scripts, `requirements.txt`, this README. **Not** committed
(regenerate locally): the source CSV, `input.txt`, `tokenizer.json`, `*.pt`
checkpoints, and logs — see [`.gitignore`](.gitignore) for the full list and the
reasons.
