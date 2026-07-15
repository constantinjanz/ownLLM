"""
bigram.py — a character-level *bigram* language model, from scratch in PyTorch.

This is Stage 1 of building a GPT the "nanoGPT" way (following Andrej Karpathy's
approach). A bigram model is the simplest possible neural language model: to
predict the next character, it looks at *only* the single current character and
nothing else. There is no notion of longer context yet — no attention, no
history. We're deliberately keeping it dumb so the moving parts are easy to see.

We only use these PyTorch primitives:
  - torch.nn.Embedding  (a lookup table of learnable vectors)
  - torch.nn.functional.cross_entropy (the loss)
  - an optimizer (AdamW)
No pre-made GPT/transformer library is imported. Every mechanism is spelled out.

Run it with:  python bigram.py
"""

import os                       # to check whether the dataset file already exists
import urllib.request           # to download the dataset if it's missing

import torch                    # the tensor library
import torch.nn as nn           # neural-network building blocks (Embedding, Module)
from torch.nn import functional as F  # stateless functions like cross_entropy, softmax


# -----------------------------------------------------------------------------
# 0. Reproducibility + hyperparameters
# -----------------------------------------------------------------------------
# Setting a fixed random seed means every run produces the *same* random numbers,
# so your loss curve and generated text are reproducible while you learn.
torch.manual_seed(1337)

# These are the knobs you'll tune. They're grouped here so they're easy to find.
batch_size = 32        # how many independent sequences we process in parallel per step
block_size = 8         # max context length. (The bigram model ignores all but the last
                       #   character, but we still slice sequences of this length so the
                       #   data-loading code is identical to later stages.)
max_iters = 3000       # how many training steps (gradient updates) to run
eval_interval = 300    # every N steps, print train/val loss so you can watch it drop
eval_iters = 200       # how many batches to average over when estimating the loss
learning_rate = 1e-2   # step size for the optimizer. A bigram model is tiny, so a
                       #   relatively large LR is fine and trains fast.
device = 'cpu'         # we're deliberately staying on CPU — this model is small enough


# -----------------------------------------------------------------------------
# 1. Get the data: tiny Shakespeare (Karpathy's input.txt)
# -----------------------------------------------------------------------------
# The dataset is a single plain-text file (~1MB) of Shakespeare's plays,
# concatenated. We download it once into this folder and reuse it thereafter.
input_file = 'input.txt'
data_url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'

if not os.path.exists(input_file):
    print(f'{input_file} not found — downloading tiny Shakespeare...')
    urllib.request.urlretrieve(data_url, input_file)
    print('download complete.')

# Read the whole file into one big Python string.
with open(input_file, 'r', encoding='utf-8') as f:
    text = f.read()

print(f'length of dataset in characters: {len(text):,}')
print('---- first 200 characters ----')
print(text[:200])
print('------------------------------')


# -----------------------------------------------------------------------------
# 2. Build a character-level tokenizer
# -----------------------------------------------------------------------------
# "Tokenizing" means turning text into integers the model can work with.
# We use the simplest scheme possible: each *character* is one token.
#
# First, find the vocabulary = the sorted set of unique characters in the text.
chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f'vocab size: {vocab_size}')
print('vocab:', ''.join(chars))

# Build two lookup dictionaries:
#   stoi = "string to integer": maps each character -> its index (0..vocab_size-1)
#   itos = "integer to string": the reverse map, index -> character
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

# encode: take a string, return a list of integers (one per character).
def encode(s):
    return [stoi[c] for c in s]

# decode: take a list of integers, return the original string.
def decode(l):
    return ''.join([itos[i] for i in l])

# Quick sanity check that encode/decode round-trip correctly.
print("encode('hii there') ->", encode('hii there'))
print("decode(encode('hii there')) ->", decode(encode('hii there')))


# -----------------------------------------------------------------------------
# 3. Split into train/val and make a random-batch loader
# -----------------------------------------------------------------------------
# Encode the *entire* dataset into one long 1-D tensor of integers.
data = torch.tensor(encode(text), dtype=torch.long)

# Use the first 90% of the data for training and hold out the last 10% for
# validation. The val split lets us check whether the model is actually learning
# to generalize, rather than just memorizing the training text.
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split):
    """Grab a random mini-batch of (inputs x, targets y).

    Returns two tensors of shape (batch_size, block_size):
      x = the context characters
      y = x shifted one position to the right, i.e. the "next character" for
          each position in x. y is the answer the model tries to predict.
    """
    # pick which split to draw from
    d = train_data if split == 'train' else val_data

    # Choose `batch_size` random starting positions. Each must leave room for a
    # full block of `block_size` characters plus the one-ahead target, so the
    # highest legal start index is len(d) - block_size.
    ix = torch.randint(len(d) - block_size, (batch_size,))

    # For each start i, x is d[i : i+block_size] and y is d[i+1 : i+block_size+1].
    # torch.stack turns the list of 1-D slices into a 2-D (batch, block) tensor.
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])

    x, y = x.to(device), y.to(device)
    return x, y


# -----------------------------------------------------------------------------
# 4. The bigram language model
# -----------------------------------------------------------------------------
class BigramLanguageModel(nn.Module):
    """Predict the next character from the current one, using a lookup table.

    The whole model is a single (vocab_size x vocab_size) embedding table.
    Row `t` of that table holds the raw scores ("logits") for what character is
    likely to come *after* character `t`. That's it — no hidden layers.
    """

    def __init__(self, vocab_size):
        super().__init__()
        # nn.Embedding is just a learnable lookup table with `vocab_size` rows,
        # each of length `vocab_size`. Given a token index, it returns that row.
        # Here each row *is* the logits over the next token, so the "embedding
        # dimension" equals the vocab size.
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx has shape (B, T): B sequences, each T tokens long (integers).
        # Looking each index up in the table gives logits of shape (B, T, C),
        # where C = vocab_size. logits[b, t] is the score distribution for the
        # token that should follow position t in sequence b.
        logits = self.token_embedding_table(idx)  # (B, T, C)

        if targets is None:
            # Generation path: we only need the predictions, no loss.
            loss = None
        else:
            # Training path: compare predictions against the true next tokens.
            # cross_entropy expects logits as (N, C) and targets as (N,), so we
            # flatten the batch and time dimensions together.
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()  # generation needs no gradients; this saves memory/time
    def generate(self, idx, max_new_tokens):
        """Extend the sequence `idx` (shape (B, T)) by max_new_tokens characters.

        At each step we predict the next character, sample one from the predicted
        probability distribution, append it, and repeat — feeding our own output
        back in as the new context ("autoregressive" generation).
        """
        for _ in range(max_new_tokens):
            # Get predictions for the current sequence.
            logits, _ = self(idx)                 # (B, T, C)
            # A bigram model only cares about the *last* time step, so keep it.
            logits = logits[:, -1, :]             # (B, C)
            # Convert raw scores to probabilities that sum to 1.
            probs = F.softmax(logits, dim=-1)     # (B, C)
            # Sample one next token per sequence, according to those probabilities.
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            # Append the new token to the running sequence and loop.
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx


# Instantiate the model and move it to our device (CPU).
model = BigramLanguageModel(vocab_size)
m = model.to(device)


# -----------------------------------------------------------------------------
# 5. Estimate loss (for clean progress reporting)
# -----------------------------------------------------------------------------
@torch.no_grad()                # we're only measuring, not training here
def estimate_loss():
    """Average the loss over several batches of train and val data.

    A single batch's loss is noisy, so we average `eval_iters` batches to get a
    smoother, more trustworthy number to print.
    """
    out = {}
    model.eval()                # switch to eval mode (no effect here, but good habit)
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()               # switch back to training mode
    return out


# -----------------------------------------------------------------------------
# 6. Train with AdamW
# -----------------------------------------------------------------------------
# AdamW is a robust, standard optimizer. It reads the gradients we compute and
# nudges every parameter in the direction that lowers the loss.
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print('\nstarting training...')
for iter in range(max_iters):
    # Every so often, print a smoothed estimate of train/val loss.
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter:4d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # --- one training step ---
    xb, yb = get_batch('train')       # sample a batch of data
    logits, loss = model(xb, yb)      # forward pass: compute predictions + loss
    optimizer.zero_grad(set_to_none=True)  # clear gradients left over from last step
    loss.backward()                   # backward pass: compute new gradients
    optimizer.step()                  # update the parameters

print('training complete.\n')


# -----------------------------------------------------------------------------
# 7. Generate a sample
# -----------------------------------------------------------------------------
# Start generation from a single token: index 0, which is the newline character.
# Shape (1, 1) = one sequence, one time step. The model grows it from there.
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print('---- generated sample (~300 chars) ----')
print(decode(m.generate(context, max_new_tokens=300)[0].tolist()))
print('---------------------------------------')
