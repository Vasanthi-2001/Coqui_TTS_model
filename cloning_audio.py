# -*- coding: utf-8 -*-
"""
Unified AI Voice Cloning Studio
Author: Vassu (Optimized)
Description:
  Combines ChatterboxTTS, Coqui XTTSv2, and Edge-TTS in a single interface.
  Supports multilingual cloning (English/Telugu) and reference-based cloning.
"""

import os
import re
import torch
import gradio as gr
import asyncio
import tempfile
import soundfile as sf
import numpy as np
import warnings
import random

# External modules
import edge_tts
from chatterbox.tts import ChatterboxTTS
from TTS.api import TTS as CoquiTTS

warnings.filterwarnings("ignore", category=UserWarning)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# -------------------- Device Configuration --------------------
DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
map_location = torch.device(DEVICE)
print(f"Using device: {DEVICE.upper()}")

# -------------------- Step 1: Fix for PyTorch 2.6+ XTTS Globals --------------------
try:
    torch.serialization.add_safe_globals([
        __import__("TTS.tts.models.xtts").tts.models.xtts.XttsAudioConfig,
        __import__("TTS.tts.configs.xtts_config", fromlist=["XttsConfig"]).XttsConfig,
    ])
    print("PyTorch 2.6+ XTTS Safe Globals fix applied successfully.")
except Exception as e:
    print(f"Safe globals patch failed: {e}")

# -------------------- Step 2: Force torch.load to use weights_only=False --------------------
import functools
_original_torch_load = torch.load

def patched_torch_load(*args, **kwargs):
    # Always disable weights_only restriction
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)

torch.load = functools.wraps(_original_torch_load)(patched_torch_load)
print("Patched torch.load globally: weights_only=False")

# -------------------- Helper Functions --------------------
def set_seed(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def split_text(text, max_len=250):
    sentences = re.split(r'(?<=[.?!,।])\s+', text.strip())
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) > max_len:
            chunks.append(current.strip())
            current = s
        else:
            current += " " + s
    if current:
        chunks.append(current.strip())
    return [c for c in chunks if len(c) > 0]

def normalize_audio(wav):
    wav = wav.astype(np.float32)
    peak = np.max(np.abs(wav))
    if peak > 0:
        wav = wav / (peak * 1.05)
    return wav

# -------------------- Model Loaders --------------------
def load_chatterbox():
    try:
        model = ChatterboxTTS.from_pretrained(device=DEVICE)
        print("Loaded ChatterboxTTS successfully.")
        return model
    except Exception as e:
        print(f"Error loading ChatterboxTTS: {e}")
        return None

def load_xtts():
    try:
        model = CoquiTTS("tts_models/multilingual/multi-dataset/xtts_v2",
                         progress_bar=False, gpu=(DEVICE == "cuda"))
        print("Loaded Coqui XTTSv2 successfully.")
        return model
    except Exception as e:
        print(f"Error loading XTTSv2: {e}")
        return None

# -------------------- Edge TTS --------------------
async def tts_edge_async(text, voice="te-IN-MohanNeural"):
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    await edge_tts.Communicate(text, voice).save(temp.name)
    return temp.name

def tts_edge(text, voice="te-IN-MohanNeural"):
    return asyncio.run(tts_edge_async(text, voice))

# -------------------- Core Generation --------------------
def generate_voice(engine, text, ref_audio, language, exaggeration, temperature,
                   seed_num, cfg_weight, min_p, top_p, repetition_penalty,
                   pitch_shift, tempo_rate):

    if not text.strip():
        return None, "Please enter text."

    # ---- EDGE TTS ----
    if engine == "Edge TTS":
        path = tts_edge(text)
        return path, "Edge-TTS output generated."

    # ---- CHATTERBOX ----
    if engine == "ChatterboxTTS":
        model = load_chatterbox()
        if not model:
            return None, "Failed to load ChatterboxTTS."
        if not ref_audio or not os.path.isfile(ref_audio):
            return None, "Please upload reference audio (.wav)."

        if seed_num != 0:
            set_seed(int(seed_num))

        chunks = split_text(text)
        audios = []
        for chunk in chunks:
            try:
                wav = model.generate(
                    chunk,
                    audio_prompt_path=ref_audio,
                    exaggeration=exaggeration,
                    temperature=temperature,
                    cfg_weight=cfg_weight,
                    min_p=min_p,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                )
                audios.append(wav.squeeze().cpu().numpy())
            except Exception as e:
                print("Error:", e)

        if not audios:
            return None, "Generation failed."

        final = np.concatenate(audios)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        sf.write(tmp.name, normalize_audio(final), model.sr)
        return tmp.name, "ChatterboxTTS cloning completed."

    # ---- XTTSv2 ----
    if engine == "Coqui XTTSv2":
        model = load_xtts()
        if not model:
            return None, "Failed to load XTTSv2."
        if not ref_audio:
            return None, "Reference audio required."

        out = os.path.join(os.getcwd(), f"output_{language}.wav")
        try:
            model.tts_to_file(text=text, speaker_wav=ref_audio,
                              language=language, file_path=out)
            # Optional pitch/tempo adjustment
            try:
                import librosa
                y, sr = librosa.load(out, sr=None)
                if pitch_shift != 0:
                    y = librosa.effects.pitch_shift(y, sr, n_steps=pitch_shift)
                if tempo_rate != 1.0:
                    y = librosa.effects.time_stretch(y, tempo_rate)
                y = normalize_audio(y)
                sf.write(out, y, sr, subtype="PCM_16")
            except Exception:
                pass
            return out, f"XTTSv2 {language.upper()} speech generated."
        except Exception as e:
            return None, f"XTTSv2 generation failed: {e}"

    return None, "Invalid engine selected."

# -------------------- Gradio Interface --------------------
with gr.Blocks(title="Unified Voice Cloning Studio") as demo:
    gr.Markdown("## Unified AI Voice Cloning & TTS Studio\nSupports ChatterboxTTS, Coqui XTTSv2 & Edge-TTS")

    engine = gr.Dropdown(["ChatterboxTTS", "Coqui XTTSv2", "Edge TTS"],
                         label="Select Engine", value="Coqui XTTSv2")
    text = gr.Textbox(label="Enter Text", lines=6,
                      placeholder="Telugu or English text here...")
    language = gr.Dropdown(["en", "te"], value="en",
                           label="Language (for XTTSv2 only)")
    ref_audio = gr.Audio(label="Reference Audio (.wav)", type="filepath")

    with gr.Accordion("Voice Settings", open=False):
        exaggeration = gr.Slider(0.25, 2, step=.05, value=0.8, label="Exaggeration (Chatterbox)")
        temperature = gr.Slider(0.05, 2, step=.05, value=0.8, label="Temperature")
        cfg_weight = gr.Slider(0.0, 1, step=.05, value=0.7, label="CFG Weight")
        seed_num = gr.Number(value=0, label="Random Seed")
        min_p = gr.Slider(0.00, 1.00, step=0.01, value=0.05, label="min_p")
        top_p = gr.Slider(0.00, 1.00, step=0.01, value=0.95, label="top_p")
        repetition_penalty = gr.Slider(1.00, 2.00, step=0.1, value=1.3,
                                       label="Repetition Penalty")
        pitch_shift = gr.Slider(-5, 5, step=0.5, value=0.0, label="Pitch Shift (XTTSv2)")
        tempo_rate = gr.Slider(0.5, 1.5, step=0.05, value=1.0, label="Tempo Rate (XTTSv2)")

    output_audio = gr.Audio(label="Output Audio", type="filepath")
    status = gr.Textbox(label="Status", interactive=False)
    run = gr.Button("Generate Voice")

    run.click(fn=generate_voice,
              inputs=[engine, text, ref_audio, language, exaggeration, temperature,
                      seed_num, cfg_weight, min_p, top_p, repetition_penalty,
                      pitch_shift, tempo_rate],
              outputs=[output_audio, status])

if __name__ == "__main__":
    demo.queue().launch(share=True)
