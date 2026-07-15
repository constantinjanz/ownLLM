"""
rap.py — standalone INFERENCE for the trained byte-level-BPE rap model.

This script only USES the model: it loads tokenizer.json + model.pt, rebuilds the
network from the config saved inside the checkpoint, and samples text. It NEVER
trains and NEVER writes to model.pt.

-----------------------------------------------------------------------------
USAGE
-----------------------------------------------------------------------------
  # one 300-token sample continuing from a newline:
  python rap.py

  # continue from a seed, two outputs, a bit more adventurous:
  python rap.py --prompt "Yo" --temperature 0.9 --top_k 100 --samples 2

  # interactive: type a line, get a continuation, repeat until you type "quit":
  python rap.py --interactive

-----------------------------------------------------------------------------
OPTIONS YOU CAN TWEAK  (see argparse help text below for the one-liners)
-----------------------------------------------------------------------------
  --prompt       seed text the model continues from. Empty = start from a newline.
  --tokens       how many tokens to generate. Higher = longer output (and slower).
  --temperature  randomness dial:
                   < 1.0  -> safer, more repetitive, "stays on rails"
                   = 1.0  -> the model's raw distribution
                   > 1.0  -> wilder, more surprising, more mistakes
  --top_k        each step, only sample from the k most likely tokens (the rest are
                 forbidden). Smaller k = safer/less weird. 0 disables the filter and
                 considers the whole 4096-token vocabulary.
  --samples      how many independent outputs to print in one run.
  --interactive  chat-style loop: your line seeds a continuation each turn.
"""

import argparse
import sys

import torch
from tokenizers import Tokenizer

# Importing gpt is safe: its training / data-loading / sampling code lives under an
# `if __name__ == "__main__"` guard, so this import just gives us the GPT class
# (and does NOT read the corpus, build an optimizer, or touch model.pt).
import gpt
from gpt import GPT

# Byte-level BPE decodes to arbitrary unicode; force UTF-8 so a non-cp1252 char in a
# sample can't crash printing on the default Windows console.
try:
    sys.stdout.reconfigure(encoding='utf-8')
except (AttributeError, ValueError):
    pass

TOKENIZER_FILE = 'tokenizer.json'
MODEL_FILE = 'model.pt'
DEVICE = 'cpu'                       # inference stays on CPU, matching training


def load_model():
    """Load tokenizer + checkpoint ONCE and return (tokenizer, model, block_size).

    The architecture is rebuilt from the `config` stored inside the checkpoint, so
    the model always matches the trained weights — even if gpt.py's default
    hyperparameters were later changed.
    """
    tokenizer = Tokenizer.from_file(TOKENIZER_FILE)
    ckpt = torch.load(MODEL_FILE, map_location=DEVICE, weights_only=False)
    config = ckpt['config']          # {block_size, n_embd, n_head, n_layer, vocab_size}

    # GPT() reads its dimensions from gpt.py's module-level globals, so point those
    # at the checkpoint's own config before constructing the model.
    gpt.vocab_size = config['vocab_size']
    gpt.block_size = config['block_size']
    gpt.n_embd = config['n_embd']
    gpt.n_head = config['n_head']
    gpt.n_layer = config['n_layer']
    gpt.device = DEVICE

    model = GPT().to(DEVICE)
    model.load_state_dict(ckpt['model'])   # load the trained weights
    model.eval()                           # eval mode: dropout OFF (inference only)

    step = ckpt.get('step', '?')
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded {MODEL_FILE}: step {step}, {n_params / 1e6:.3f}M params, "
          f"vocab {config['vocab_size']}, block_size {config['block_size']}")
    return tokenizer, model, config['block_size']


@torch.no_grad()
def generate(tokenizer, model, block_size, prompt, tokens, temperature, top_k):
    """Encode the prompt, generate a continuation, decode back to text."""
    # Encode the seed. Empty prompt -> start from a newline token.
    ids = tokenizer.encode(prompt).ids if prompt else (tokenizer.encode('\n').ids or [0])
    # Crop to the last block_size tokens: the positional-embedding table only has
    # block_size rows, so the context fed to the model can never be longer.
    ids = ids[-block_size:]
    context = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    out = model.generate(context, max_new_tokens=tokens,
                         temperature=temperature, top_k=top_k)
    return tokenizer.decode(out[0].tolist())


def main():
    parser = argparse.ArgumentParser(
        description="Generate rap lyrics with the trained BPE model (inference only).")
    parser.add_argument('--prompt', type=str, default='',
                        help="seed text to continue from (default: start from a newline)")
    parser.add_argument('--tokens', type=int, default=300,
                        help="how many tokens to generate (default 300; higher = longer/slower)")
    parser.add_argument('--temperature', type=float, default=0.8,
                        help="randomness: <1 safer/repetitive, 1 raw, >1 wilder (default 0.8)")
    parser.add_argument('--top_k', type=int, default=100,
                        help="sample only from the k most likely tokens; 0 disables (default 100)")
    parser.add_argument('--samples', type=int, default=1,
                        help="how many separate outputs to generate (default 1)")
    parser.add_argument('--interactive', action='store_true',
                        help="loop: type a line -> get a continuation; type 'quit' to exit")
    args = parser.parse_args()

    # top_k of 0 (or negative) means "no top-k filtering" -> consider the whole vocab.
    top_k = args.top_k if args.top_k and args.top_k > 0 else None

    # gpt.py sets a fixed seed (1337) on import for TRAINING reproducibility. For an
    # inference tool we want fresh output on each run, so reseed nondeterministically.
    # (For reproducible samples instead, replace this with torch.manual_seed(<int>).)
    torch.seed()

    tokenizer, model, block_size = load_model()

    # ---- interactive mode: chat-style continuation loop ----
    if args.interactive:
        print("\ninteractive mode — type a line and press Enter for a continuation.")
        print("type 'quit' to exit.\n")
        while True:
            try:
                line = input('you> ')
            except EOFError:                 # Ctrl-D / piped EOF -> exit cleanly
                break
            if line.strip().lower() == 'quit':
                break
            text = generate(tokenizer, model, block_size, line,
                            args.tokens, args.temperature, top_k)
            print('\n' + text + '\n')
        print('bye.')
        return

    # ---- batch mode: print N samples with a separator between them ----
    for i in range(args.samples):
        text = generate(tokenizer, model, block_size, args.prompt,
                        args.tokens, args.temperature, top_k)
        print(f"\n===== sample {i + 1}/{args.samples} "
              f"(temperature={args.temperature}, top_k={top_k}, tokens={args.tokens}) =====")
        print(text)
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
