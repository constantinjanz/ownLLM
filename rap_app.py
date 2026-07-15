"""
rap_app.py — a dead-simple LOCAL web UI for the trained rap-lyrics model.

Pure inference: it reuses rap.py's loader/generator exactly (load tokenizer.json +
model.pt, rebuild from the checkpoint config, eval() on CPU). It NEVER trains and
NEVER writes model.pt. Every generation is auto-appended to lyrics_history.txt.

Run:   python rap_app.py       then open  http://127.0.0.1:7860
Offline-only: binds to 127.0.0.1, share=False, analytics disabled.
"""

import os
import datetime

# Make sure Gradio never phones home — keeps everything working offline.
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import gradio as gr

# Reuse rap.py's inference path verbatim (importing it does NOT train — rap.py's
# CLI code is under its own __main__ guard, and gpt.py's training is guarded too).
from rap import load_model, generate

HISTORY_FILE = 'lyrics_history.txt'
URL = 'http://127.0.0.1:7860'

# ---- load the model ONCE at startup ----
tokenizer, model, block_size = load_model()


def save_to_history(prompt, temperature, top_k, tokens, text):
    """Append one generation (with a timestamp + the settings used) to the log."""
    stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    seed = prompt if prompt.strip() else '(newline)'
    entry = (
        f"\n{'=' * 70}\n"
        f"[{stamp}] seed={seed!r} | temperature={temperature} | "
        f"top_k={top_k} | tokens={tokens}\n"
        f"{'-' * 70}\n"
        f"{text}\n"
    )
    # Append + flush so nothing is ever lost, even if the app is killed.
    with open(HISTORY_FILE, 'a', encoding='utf-8') as f:
        f.write(entry)
        f.flush()


def generate_lyrics(prompt, temperature, top_k, tokens):
    """Gradio callback: generate lyrics, auto-save, return the text."""
    top_k = int(top_k) if int(top_k) > 0 else None   # 0 (or less) = top-k off
    text = generate(tokenizer, model, block_size,
                    prompt, int(tokens), float(temperature), top_k)
    save_to_history(prompt, temperature, top_k, int(tokens), text)
    return text


# ---- build the UI ----
with gr.Blocks(title='Rap Lyrics Generator') as demo:
    gr.Markdown(
        "# 🎤 Rap Lyrics Generator\n"
        "Type an optional starting line, tune the sliders, hit **Generate**. "
        "Every result is auto-saved to `lyrics_history.txt`."
    )
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label='Starting line (optional)',
                placeholder='e.g. Yo   —  leave blank to start from scratch',
                lines=2,
            )
            temperature = gr.Slider(
                0.2, 1.4, value=0.8, step=0.05,
                label='Creativity (temperature)',
                info='lower = safer/repetitive, higher = wilder',
            )
            top_k = gr.Slider(
                0, 400, value=100, step=10,
                label='Top-k (0 = off)',
                info='only sample from the k most likely tokens; 0 uses the whole vocab',
            )
            tokens = gr.Slider(
                50, 800, value=300, step=10,
                label='Length (tokens)',
                info='how much to generate (longer = slower)',
            )
            go = gr.Button('Generate', variant='primary')
        with gr.Column(scale=2):
            output = gr.Textbox(label='Lyrics', lines=22)

    go.click(
        generate_lyrics,
        inputs=[prompt, temperature, top_k, tokens],
        outputs=output,
    )


if __name__ == '__main__':
    print(f'\nRap app starting — open {URL} in your browser.\n')
    demo.launch(server_name='127.0.0.1', server_port=7860,
                share=False, inbrowser=False)
