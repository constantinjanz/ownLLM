"""
gpt.py — a small GPT-style subword (BPE) transformer, from scratch in PyTorch.

Tokenization is byte-level BPE (vocab 4096, loaded from tokenizer.json). Earlier
this file used a character-level vocab; see gpt_char.py for that milestone.

This is Stage 2 of the nanoGPT-style build (following Andrej Karpathy). In Stage 1
(bigram.py) the model could only look at the *single* previous character. Here we
give it real context: a stack of Transformer blocks where every position can
*attend* to all earlier positions in the sequence. That's the whole idea behind
GPT — "attention is all you need."

Everything is implemented with plain torch primitives (nn.Linear, nn.Embedding,
nn.LayerNorm, softmax, matmul). We do NOT import any pre-made GPT / transformer /
nanoGPT library — every mechanism is spelled out and commented.

-----------------------------------------------------------------------------
HOW TO USE
-----------------------------------------------------------------------------
  python gpt.py

  * First run: trains for `max_iters` steps, saves weights to model.pt, then
    prints a ~500-character sample.
  * Later runs: if model.pt already exists, it is LOADED and we skip straight to
    generation — so you can re-sample instantly without retraining.

  * To FORCE A RETRAIN: delete model.pt (e.g. `del model.pt` on Windows,
    `rm model.pt` on macOS/Linux) and run again.

-----------------------------------------------------------------------------
HOW TO SCALE THE MODEL UP OR DOWN  (edit the hyperparameters block below)
-----------------------------------------------------------------------------
  Bigger / smarter (but slower, needs more RAM):
    - raise n_embd     (width of each token vector)
    - raise n_layer    (how many Transformer blocks are stacked = depth)
    - raise n_head     (number of parallel attention heads; n_embd must stay
                        divisible by n_head)
    - raise block_size (how far back the model can look = context length)
    - raise max_iters  (train longer)
  Smaller / faster (for quick experiments on a weak CPU):
    - lower those same knobs.
  Other knobs:
    - dropout        : raise to fight overfitting on small data, lower if
                       underfitting.
    - learning_rate  : transformers like a smallish LR (~3e-4). Too high diverges.
    - batch_size     : more = smoother gradients but more RAM per step.
"""

import os                       # file existence checks + cpu_count
import sys                       # reconfigure stdout so unicode samples don't crash on Windows
import time                      # step-rate logging during training
import urllib.request           # download the dataset if missing

import torch
import torch.nn as nn
from torch.nn import functional as F
from tokenizers import Tokenizer   # Hugging Face subword (BPE) tokenizer

# Byte-level BPE decodes to arbitrary unicode; the default Windows console is
# cp1252 and would crash when a sample (or log redirect) contains such a char.
# Force UTF-8 so both interactive and file-redirected output are safe.
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except (AttributeError, ValueError):
    pass


# -----------------------------------------------------------------------------
# Hyperparameters — CPU-friendly defaults. Edit these to scale up/down.
# -----------------------------------------------------------------------------
batch_size = 32        # how many independent sequences we train on in parallel
block_size = 128       # context length: max number of previous chars the model sees
n_embd = 256           # embedding dimension = width of each token's vector
n_head = 8             # number of attention heads (n_embd must be divisible by this)
n_layer = 6            # how many Transformer Blocks we stack (the model's depth)
dropout = 0.1          # fraction of activations randomly zeroed during training
learning_rate = 3e-4   # AdamW step size — transformers prefer a small LR
max_iters = 12000      # total training steps
eval_interval = 500    # print train/val loss every this many steps
eval_iters = 200       # how many batches to average when estimating loss
device = 'cpu'         # staying on CPU on purpose

# Sampling controls (used only by generate(), not by training):
#   temperature < 1.0 -> sharper / safer / more repetitive
#   temperature = 1.0 -> raw model distribution
#   temperature > 1.0 -> flatter / more random / more mistakes
temperature = 1.0      # divide logits by this before softmax
#   top_k keeps only the k most likely next-chars each step (rest set to -inf).
#   Smaller k = safer, less weird. Set to None to disable and consider all chars.
top_k = None           # e.g. 40 to sample only from the 40 most likely chars

# Reproducibility: same seed -> same random numbers -> same run every time.
torch.manual_seed(1337)

# Use most CPU cores for the matrix multiplies, but deliberately leave ~2 free so
# the laptop stays usable while a long training run churns in the background.
torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))


# -----------------------------------------------------------------------------
# 1. Data: training corpus location. The actual read + encode happens in the
#    __main__ block at the bottom, so importing gpt.py for inference (e.g. from
#    rap.py) never loads the corpus.
# -----------------------------------------------------------------------------
input_file = 'input.txt'
data_url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'


# -----------------------------------------------------------------------------
# 2. Subword (BPE) tokenizer: load the pre-trained byte-level BPE from disk
# -----------------------------------------------------------------------------
# We no longer build a char vocab. Instead we load tokenizer.json (trained by
# train_tokenizer.py: byte-level BPE, vocab_size=4096). Each id is now a subword
# piece rather than a single character, so sequences are ~4x shorter per char and
# the model sees more real context inside the same block_size window.
tokenizer_file = 'tokenizer.json'
if not os.path.exists(tokenizer_file):
    raise FileNotFoundError(
        f'{tokenizer_file} not found — run "python train_tokenizer.py" first '
        f'to train the BPE tokenizer.')

tokenizer = Tokenizer.from_file(tokenizer_file)
vocab_size = tokenizer.get_vocab_size()   # 4096 — drives the embedding + lm_head sizes

def encode(s):
    return tokenizer.encode(s).ids        # string -> list of token ids

def decode(l):
    return tokenizer.decode(l)            # list of token ids -> string


# -----------------------------------------------------------------------------
# 3. Random batch loader (identical idea to bigram.py). It reads the module-level
#    train_data / val_data tensors, which are built in the __main__ block below.
# -----------------------------------------------------------------------------
def get_batch(split):
    """Return a random batch (x, y), each of shape (batch_size, block_size).

    x = a block of context characters.
    y = x shifted one to the right = the target "next char" at every position.
    Because the model is causal, every position t in x predicts y[t] using only
    x[0..t], so a single block yields block_size training examples at once.
    """
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))       # random starts
    x = torch.stack([d[i:i + block_size] for i in ix])           # (B, T)
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])   # (B, T)
    x, y = x.to(device), y.to(device)
    return x, y


# -----------------------------------------------------------------------------
# 4. Model components — each is a small, clearly named nn.Module
# -----------------------------------------------------------------------------

class Head(nn.Module):
    """ONE self-attention head — the core "communication" mechanism.

    Intuition: each token emits a QUERY ("what am I looking for?") and a KEY
    ("what do I contain?"). A token attends to earlier tokens whose key matches
    its query. It then gathers a weighted mix of their VALUES ("what I'll share").
    """

    def __init__(self, head_size):
        super().__init__()
        # Three linear projections, no bias. They map each n_embd vector into a
        # head_size-dim key / query / value.
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # A lower-triangular matrix of ones, registered as a buffer (saved with the
        # model but NOT a trainable parameter). It's the causal mask: row t has 1s
        # in columns 0..t and 0s afterward, so position t can only see <= t.
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape                     # batch, time (tokens), channels (n_embd)
        k = self.key(x)                       # (B, T, head_size)
        q = self.query(x)                     # (B, T, head_size)

        # Attention scores = how much each query matches each key.
        # Scale by 1/sqrt(head_size) so the softmax stays well-conditioned
        # (without it, large dot products push softmax into tiny gradients).
        wei = q @ k.transpose(-2, -1) * (C ** -0.5)   # (B, T, T)

        # Causal masking: forbid attending to the future by setting those scores
        # to -inf, which become 0 after softmax.
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))   # (B, T, T)
        wei = F.softmax(wei, dim=-1)          # normalize to weights that sum to 1
        wei = self.dropout(wei)               # randomly drop some attention links

        # Weighted sum of the value vectors = what each token actually reads.
        v = self.value(x)                     # (B, T, head_size)
        out = wei @ v                         # (B, T, head_size)
        return out


class MultiHeadAttention(nn.Module):
    """Several attention heads running in PARALLEL, then combined.

    One head can only track one kind of relationship. Running n_head smaller
    heads lets the model attend to several different things at once (e.g. one
    head tracks the previous letter, another tracks matching quotes, etc.).
    """

    def __init__(self, n_head, head_size):
        super().__init__()
        # A list of independent heads. Each outputs head_size channels; together
        # they output n_head * head_size = n_embd channels.
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_head)])
        # After concatenating the heads, project back into n_embd space so the
        # result can be added to the residual stream and fed to the next layer.
        self.proj = nn.Linear(head_size * n_head, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Run every head on x and concatenate their outputs along the channel dim.
        out = torch.cat([h(x) for h in self.heads], dim=-1)   # (B, T, n_embd)
        # Linear mix of the heads' information, plus dropout.
        out = self.dropout(self.proj(out))                    # (B, T, n_embd)
        return out


class FeedForward(nn.Module):
    """A per-token MLP applied after attention.

    Attention lets tokens COMMUNICATE (move information between positions). The
    feed-forward layer then lets each token individually THINK about the mixed
    information — a little non-linear computation applied at every position
    independently. The inner layer is 4x wider (a standard Transformer ratio),
    giving the network room to compute richer features before compressing back.
    """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),    # expand to 4x width
            nn.ReLU(),                        # non-linearity (lets it learn non-linear maps)
            nn.Linear(4 * n_embd, n_embd),    # project back down to n_embd
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One Transformer block: communication (attention) + computation (MLP).

    Two design choices make DEEP stacks of these trainable:

      * RESIDUAL CONNECTIONS (x = x + sublayer(x)): instead of replacing x, each
        sublayer adds a *correction* to it. This creates a "gradient highway" so
        signals flow cleanly back through many layers, avoiding vanishing
        gradients. Each block only has to learn a small refinement.

      * PRE-NORM LAYERNORM (norm applied BEFORE each sublayer): LayerNorm
        rescales each token's vector to zero mean / unit variance, keeping
        activations in a stable range so training doesn't blow up or stall.
        Applying it before the sublayer (pre-norm) keeps the residual path itself
        un-normalized, which is what makes very deep transformers stable.
    """

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head          # split width evenly across heads
        self.sa = MultiHeadAttention(n_head, head_size)   # self-attention sublayer
        self.ffwd = FeedForward(n_embd)                    # feed-forward sublayer
        self.ln1 = nn.LayerNorm(n_embd)       # norm before attention
        self.ln2 = nn.LayerNorm(n_embd)       # norm before feed-forward

    def forward(self, x):
        # Note the "x = x + ..." residual form on both sublayers.
        x = x + self.sa(self.ln1(x))          # attend, add back into the stream
        x = x + self.ffwd(self.ln2(x))        # think, add back into the stream
        return x


class GPT(nn.Module):
    """The full model: embeddings -> stack of Blocks -> final norm -> vocab head."""

    def __init__(self):
        super().__init__()
        # Token embedding: maps each character id to a learned n_embd vector.
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # Positional embedding: a learned vector per position (0..block_size-1).
        # Attention itself is order-agnostic, so we ADD position info explicitly,
        # otherwise "abc" and "cba" would look identical to the model.
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # The Transformer stack.
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)              # final LayerNorm
        self.lm_head = nn.Linear(n_embd, vocab_size)  # project to next-char logits

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                      # (B, T, n_embd)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (T, n_embd)
        x = tok_emb + pos_emb            # sum token identity + position -> (B, T, n_embd)
        x = self.blocks(x)               # run through the Transformer stack
        x = self.ln_f(x)                 # final normalize
        logits = self.lm_head(x)         # (B, T, vocab_size) next-char scores

        if targets is None:
            loss = None
        else:
            # Flatten batch+time for cross_entropy: (B*T, C) vs (B*T,).
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Autoregressive sampling: predict next char, append, repeat.

        temperature: divides the logits before softmax. <1 sharpens the
            distribution (safer, more repetitive), >1 flattens it (wilder).
        top_k: if set, keep only the k highest-scoring next-chars and set all
            others to -inf, so the model can never pick a very unlikely char.
            None disables it (consider the whole vocabulary).
        """
        for _ in range(max_new_tokens):
            # CRITICAL: crop context to the last block_size tokens. The positional
            # embedding table only has block_size rows, so we can never feed more.
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)            # (B, T, C)
            logits = logits[:, -1, :]             # keep only the last time step (B, C)
            # temperature scaling (guard against divide-by-zero).
            logits = logits / max(temperature, 1e-8)
            # top-k filtering: zero out everything except the k most likely chars.
            if top_k is not None:
                k = min(top_k, logits.size(-1))               # can't keep more than vocab
                v, _ = torch.topk(logits, k)                  # (B, k) the k largest logits
                # v[:, [-1]] is the k-th largest per row; anything below it -> -inf
                logits[logits < v[:, [-1]]] = float('-inf')
            probs = F.softmax(logits, dim=-1)     # scores -> probabilities
            idx_next = torch.multinomial(probs, num_samples=1)   # sample one (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)              # append (B, T+1)
        return idx


# -----------------------------------------------------------------------------
# 5. Loss estimation — average over several batches for a stable number
# -----------------------------------------------------------------------------
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()                      # eval mode: turns OFF dropout
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()                     # back to train mode: dropout ON
    return out


# -----------------------------------------------------------------------------
# 6. Checkpoint config + atomic save helper.
#    The model build, resume decision, training loop, and sampling all live in
#    the __main__ block below (section 8). That way `import gpt` — e.g. from
#    rap.py for inference — never builds an optimizer, reads model.pt, or trains.
# -----------------------------------------------------------------------------
model_file = 'model.pt'          # the live checkpoint
prev_file = 'model_prev.pt'      # the previous checkpoint, kept as a safety copy
checkpoint_interval = 200        # save every this many steps (and once at the end)

# The subset of hyperparameters that MUST match for a checkpoint to be resumable.
# These define the tensor SHAPES (and the tokenizer size). If any of them differ,
# the saved weights won't fit this model, so we start fresh instead of crashing.
CKPT_CONFIG = {
    'block_size': block_size,
    'n_embd': n_embd,
    'n_head': n_head,
    'n_layer': n_layer,
    'vocab_size': vocab_size,
}


def save_checkpoint(step):
    """Atomically persist {weights, optimizer, step, config} to model.pt.

    Crash-safety: we write to a temp file first, then rename the CURRENT good
    model.pt to model_prev.pt, then atomically rename the temp over model.pt.
    A power loss can interrupt at most one rename, so at least one of
    {model.pt, model_prev.pt} is always a complete, uncorrupted checkpoint.
    """
    ckpt = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'step': step,                 # number of steps COMPLETED so far
        'config': CKPT_CONFIG,
    }
    tmp = model_file + '.tmp'
    torch.save(ckpt, tmp)                     # 1. write new checkpoint to a temp file
    if os.path.exists(model_file):
        os.replace(model_file, prev_file)     # 2. demote current good copy -> model_prev.pt
    os.replace(tmp, model_file)               # 3. atomically promote temp -> model.pt


# -----------------------------------------------------------------------------
# 7. Loss estimation over the corpus (used only during training). Defined at
#    module level; it reads the module-level `model` built in __main__.
# -----------------------------------------------------------------------------
# (estimate_loss is defined above in section 5.)


# -----------------------------------------------------------------------------
# 8. Entry point — TRAINING / SAMPLING. Guarded by __main__ so that importing
#    this module for inference does NOT load the corpus, build an optimizer,
#    read model.pt, or train. Running `python gpt.py` behaves exactly as before.
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # ---- load + tokenize the training corpus (download once if missing) ----
    if not os.path.exists(input_file):
        print(f'{input_file} not found - downloading tiny Shakespeare...')
        urllib.request.urlretrieve(data_url, input_file)
        print('download complete.')
    with open(input_file, 'r', encoding='utf-8') as f:
        text = f.read()

    # Encode the whole corpus to token ids, then split 90/10 into train/val.
    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data = data[:n]     # first 90% for training
    val_data = data[n:]       # last 10% held out to check generalization

    # ---- build the model and report its size ----
    model = GPT().to(device)
    # Report the model's size so you can see the effect of scaling the hyperparameters.
    print(f'{sum(p.numel() for p in model.parameters())/1e6:.3f} M parameters')

    # The optimizer is created up front so we can save/restore its state (AdamW keeps
    # running moment estimates per parameter — losing them makes a resume lurch).
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # ---- decide: resume from a matching checkpoint, or start fresh? ----
    start_iter = 0
    if os.path.exists(model_file):
        ckpt = torch.load(model_file, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and ckpt.get('config') == CKPT_CONFIG:
            model.load_state_dict(ckpt['model'])
            optimizer.load_state_dict(ckpt['optimizer'])
            start_iter = ckpt['step']
            print(f'{model_file} matches this config -> RESUMING from step {start_iter}.')
        else:
            print(f'{model_file} exists but its hyperparameters/vocab differ '
                  f'-> starting FRESH from step 0.')
    else:
        print('no checkpoint found -> starting FRESH from step 0.')

    # ---- train (or, if the checkpoint is already complete, skip to generation) ----
    if start_iter >= max_iters:
        print(f'checkpoint already at step {start_iter} >= max_iters ({max_iters}) '
              f'-> training complete, skipping to generation.')
    else:
        print(f'training from step {start_iter} to {max_iters}...', flush=True)
        train_t0 = time.perf_counter()             # wall-clock anchor for step-rate logging
        for iter in range(start_iter, max_iters):
            # Periodically report smoothed train/val loss (the expensive eval pass).
            if iter % eval_interval == 0 or iter == max_iters - 1:
                losses = estimate_loss()
                print(f"step {iter:4d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}", flush=True)

            xb, yb = get_batch('train')            # sample a batch
            logits, loss = model(xb, yb)           # forward: predictions + loss
            optimizer.zero_grad(set_to_none=True)  # reset gradients
            loss.backward()                        # backward: compute gradients
            optimizer.step()                       # update parameters

            # Lightweight step-by-step progress line (raw batch loss + step rate).
            # This is cheap (no extra forward passes) and flushed so a tailed log
            # file shows live progress even with the terminal closed.
            done = iter + 1 - start_iter
            rate = done / (time.perf_counter() - train_t0)   # steps per second so far
            print(f"  step {iter + 1:4d}/{max_iters} | loss {loss.item():.4f} | "
                  f"{rate:.3f} it/s", flush=True)

            # Checkpoint every `checkpoint_interval` completed steps.
            if (iter + 1) % checkpoint_interval == 0:
                save_checkpoint(iter + 1)
                print(f"  [checkpoint] saved {model_file} at step {iter + 1}", flush=True)

        # Final checkpoint at the very end (covers the case max_iters isn't a
        # multiple of checkpoint_interval).
        save_checkpoint(max_iters)
        print(f'training complete - saved checkpoint to {model_file}')

    # ---- generate a sample ----
    # Seed generation with the newline token (its id is tokenizer-specific now, not 0).
    seed_ids = encode('\n') or [0]
    context = torch.tensor([seed_ids], dtype=torch.long, device=device)
    print(f'\n---- generated sample (~500 chars, temperature={temperature}, top_k={top_k}) ----')
    print(decode(model.generate(context, max_new_tokens=500,
                                temperature=temperature, top_k=top_k)[0].tolist()))
    print('---------------------------------------')
