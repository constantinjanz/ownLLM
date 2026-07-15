"""
train_tokenizer.py — train a small byte-level BPE tokenizer on input.txt.

We move from a character-level vocab to subword (BPE) tokens. Byte-level BPE
starts from the 256 raw bytes (so it can never hit an unknown character) and
greedily merges the most frequent adjacent pairs until it reaches vocab_size.
The result is saved to tokenizer.json and later loaded by gpt.py.
"""

from tokenizers import ByteLevelBPETokenizer, Tokenizer

INPUT_FILE = 'input.txt'
TOKENIZER_FILE = 'tokenizer.json'
VOCAB_SIZE = 4096

# Train a byte-level BPE tokenizer directly on the raw text file.
tokenizer = ByteLevelBPETokenizer()
tokenizer.train(
    files=[INPUT_FILE],
    vocab_size=VOCAB_SIZE,
    min_frequency=2,
    special_tokens=[],   # no special tokens — this is a plain LM over raw text
)

# Save as a single self-contained tokenizer.json (loadable via Tokenizer.from_file).
tokenizer.save(TOKENIZER_FILE)

# ---- Verify: reload from disk exactly as gpt.py will, then sanity-check. ----
tok = Tokenizer.from_file(TOKENIZER_FILE)
print(f'final vocab size: {tok.get_vocab_size()}')

test_line = "But soft, what light through yonder window breaks?"
enc = tok.encode(test_line)
print(f'\ntest line: {test_line!r}')
print(f'num tokens: {len(enc.ids)}')
print(f'token ids: {enc.ids}')
print(f'token pieces: {enc.tokens}')

decoded = tok.decode(enc.ids)
print(f'\ndecoded:   {decoded!r}')
print(f'round-trips exactly: {decoded == test_line}')
