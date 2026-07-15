"""
time_50.py — measure the new BPE setup's speed WITHOUT starting the real run.

To keep the numbers honest and gpt.py pristine, we execute gpt.py's own setup
prefix (everything up to, but not including, the training loop). That gives us
the real model, optimizer, get_batch and estimate_loss, then we:

  * time exactly 50 real training steps (after a few warmup steps),
  * time one estimate_loss() eval pass,
  * time one atomic checkpoint save,

and extrapolate the full max_iters run, accounting for the periodic eval passes
and checkpoint I/O.
"""

import time
import torch

# ---- Run gpt.py's setup, stopping right before the training loop. ----
with open('gpt.py', 'r', encoding='utf-8') as f:
    src = f.read()
marker = '# ---- train (or, if the checkpoint is already complete, skip to generation) ----'
setup_src = src.split(marker)[0]

ns = {'__name__': '__gpt_setup__'}
exec(compile(setup_src, 'gpt.py', 'exec'), ns)

model = ns['model']
optimizer = ns['optimizer']
get_batch = ns['get_batch']
estimate_loss = ns['estimate_loss']
CKPT_CONFIG = ns['CKPT_CONFIG']
max_iters = ns['max_iters']
eval_interval = ns['eval_interval']
eval_iters = ns['eval_iters']
checkpoint_interval = ns['checkpoint_interval']
vocab_size = ns['vocab_size']

n_params = sum(p.numel() for p in model.parameters())

# ---- one training step, factored out so warmup and timed loop are identical ----
def training_step():
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

model.train()

# A few warmup steps so lazy allocations / thread pools don't skew the measurement.
for _ in range(3):
    training_step()

# ---- time exactly 50 real training steps ----
t0 = time.perf_counter()
for _ in range(50):
    training_step()
t1 = time.perf_counter()
sec_per_step = (t1 - t0) / 50

# ---- time one eval pass (estimate_loss runs 2*eval_iters forward batches) ----
te0 = time.perf_counter()
estimate_loss()
te1 = time.perf_counter()
sec_per_eval = te1 - te0

# ---- time one checkpoint serialize+write (~60MB), to a scratch file we delete ----
# We do NOT call the real save_checkpoint here: that would overwrite the live
# model.pt and disturb the fresh-start the real run needs. The os.replace() renames
# it does on top of this are sub-millisecond, so this torch.save is the honest cost.
import os
scratch = 'model.pt.timing_tmp'
ckpt = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'step': 0, 'config': CKPT_CONFIG}
tc0 = time.perf_counter()
torch.save(ckpt, scratch)
tc1 = time.perf_counter()
sec_per_ckpt = tc1 - tc0
os.remove(scratch)

# ---- extrapolate the full run ----
# Evals fire at iter % eval_interval == 0 (iters 0, 500, ..., 7500) plus once at
# iter == max_iters - 1. That last one lands on 7999, which is NOT a multiple of
# 500, so it is an additional eval.
eval_iters_hit = set(range(0, max_iters, eval_interval)) | {max_iters - 1}
n_evals = len(eval_iters_hit)
# Checkpoints: every checkpoint_interval steps, plus a final save at the end.
n_ckpts = max_iters // checkpoint_interval + 1

train_time = max_iters * sec_per_step
eval_time = n_evals * sec_per_eval
ckpt_time = n_ckpts * sec_per_ckpt
total_sec = train_time + eval_time + ckpt_time

print('\n' + '=' * 60)
print('TIMING @ BPE setup (vocab_size = %d)' % vocab_size)
print('=' * 60)
print(f'parameters              : {n_params:,}  ({n_params/1e6:.3f} M)')
print(f'sec / training step     : {sec_per_step:.4f} s   (mean of 50 steps)')
print(f'sec / eval pass         : {sec_per_eval:.3f} s   (2 x {eval_iters} batches)')
print(f'sec / checkpoint save   : {sec_per_ckpt:.3f} s')
print('-' * 60)
print(f'# training steps        : {max_iters}')
print(f'# eval passes           : {n_evals}')
print(f'# checkpoint saves      : {n_ckpts}')
print('-' * 60)
print(f'train  time : {train_time/3600:.3f} h   ({train_time:.0f} s)')
print(f'eval   time : {eval_time/3600:.3f} h   ({eval_time:.0f} s)')
print(f'ckpt   time : {ckpt_time/3600:.3f} h   ({ckpt_time:.0f} s)')
print('-' * 60)
print(f'ESTIMATED TOTAL : {total_sec/3600:.2f} hours   ({total_sec:.0f} s)')
print('=' * 60)
