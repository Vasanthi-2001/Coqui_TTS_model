# AI_VOICE_CLONING_TOOL.py
# -*- coding: utf-8 -*-
"""
Unified AI Voice Cloning & TTS Studio (Single-file)
Author: Vassu (Optimized)
Description:
  Voice cloning + multilingual TTS (Coqui XTTSv2, ChatterboxTTS, Edge-TTS)
  Compact centered UI with lavender background, dark black text, green button, and blue sliders
  Fixed: natural playback speed for English voices (no fast playback)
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
import functools
import glob
from typing import Optional

# external packages
import edge_tts
from chatterbox.tts import ChatterboxTTS
from TTS.api import TTS as CoquiTTS

warnings.filterwarnings("ignore", category=UserWarning)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
map_location = torch.device(DEVICE)
print(f"Using device: {DEVICE.upper()}")

# --- Safe globals patch ---
try:
    torch.serialization.add_safe_globals([
        __import__("TTS.tts.models.xtts").tts.models.xtts.XttsAudioConfig,
        __import__("TTS.tts.configs.xtts_config", fromlist=["XttsConfig"]).XttsConfig,
    ])
    print("PyTorch XTTS Safe Globals fix applied.")
except Exception as e:
    print("Safe globals patch skipped:", e)

_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)
torch.load = functools.wraps(_original_torch_load)(_patched_torch_load)

# -------------------- UTILITIES --------------------

def set_seed(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def split_text(text: str, max_len: int = 250):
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

def normalize_audio(wav: np.ndarray):
    wav = wav.astype(np.float32)
    peak = np.max(np.abs(wav)) if wav.size else 0.0
    if peak > 0:
        wav = wav / (peak * 1.05)
    return wav

# -------------------- MODEL LOADERS --------------------

def load_chatterbox():
    try:
        model = ChatterboxTTS.from_pretrained(device=DEVICE)
        print("Loaded ChatterboxTTS successfully.")
        return model
    except Exception as e:
        print("Error loading ChatterboxTTS:", e)
        return None

def load_xtts():
    try:
        model = CoquiTTS("tts_models/multilingual/multi-dataset/xtts_v2",
                         progress_bar=False, gpu=(DEVICE == "cuda"))
        print("Loaded Coqui XTTSv2 successfully.")
        return model
    except Exception as e:
        print("Error loading XTTSv2:", e)
        return None

# -------------------- EDGE TTS --------------------

async def _tts_edge_async(text: str, voice: str = "en-US-GuyNeural"):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(tmp.name)
    return tmp.name

def tts_edge(text: str, voice: str = "en-US-GuyNeural"):
    return asyncio.run(_tts_edge_async(text, voice))

# -------------------- VOICE DATABASE --------------------

priority_voices = ["Archid", "Autonoe", "Despina", "Callirrhoe"]
male_extra = ["Puck", "Charon", "Fenrir", "Orus", "Algenib", "Algieba", "Alnilam",
              "Enceladus", "Iapetus", "Rasalgethi", "Sadachbia", "Sadaltagar",
              "Schedar", "Umbriel", "Zubenelgenubi"]
female_extra = ["Aoede", "Kore", "Leda", "Zephyr", "Erinome", "Gacrux",
                "Laomedeia", "Pulcherrima", "Sulafat", "Vindemiatrix", "Achernar"]

combined = list(dict.fromkeys(priority_voices + male_extra + female_extra))
combined.append("Upload custom reference audio...")

MALE_VOICE_FOLDER = os.path.join(os.getcwd(), "voices", "male")
FEMALE_VOICE_FOLDER = os.path.join(os.getcwd(), "voices", "female")

def find_voice_file_by_name(voice_name: str) -> Optional[str]:
    for folder in (MALE_VOICE_FOLDER, FEMALE_VOICE_FOLDER):
        if not os.path.isdir(folder):
            continue
        for ext in ("*.wav", "*.flac", "*.mp3"):
            for p in glob.glob(os.path.join(folder, ext)):
                base = os.path.splitext(os.path.basename(p))[0].lower()
                if base == voice_name.lower():
                    return p
    return None

# -------------------- VOICE GENERATION CORE --------------------

def generate_voice(engine, voice_name, text, uploaded_ref, language,
                   exaggeration, temperature, cfg_weight, seed_num,
                   pitch_shift, tempo_rate):
    if not text.strip():
        return None, "Please enter text."

    ref_audio_path = uploaded_ref or (
        find_voice_file_by_name(voice_name)
        if voice_name != "Upload custom reference audio..." else None
    )

    # EDGE TTS
    if engine == "Edge TTS":
        try:
            out = tts_edge(text)
            return out, "Edge TTS generated successfully (natural speed)."
        except Exception as e:
            return None, f"Edge TTS failed: {e}"

    # CHATTERBOX
    if engine == "ChatterboxTTS":
        if not ref_audio_path or not os.path.isfile(ref_audio_path):
            return None, "ChatterboxTTS requires a reference audio."
        model = load_chatterbox()
        if not model:
            return None, "Failed to load ChatterboxTTS."
        if seed_num and int(seed_num) != 0:
            set_seed(int(seed_num))
        chunks = split_text(text)
        audios = []
        for chunk in chunks:
            try:
                wav = model.generate(
                    chunk,
                    audio_prompt_path=ref_audio_path,
                    exaggeration=exaggeration,
                    temperature=temperature,
                    cfg_weight=cfg_weight,
                )
                arr = wav.squeeze().cpu().numpy()
                audios.append(arr)
            except Exception as e:
                print("Chatterbox error:", e)
        if not audios:
            return None, "Generation failed (Chatterbox)."
        final = np.concatenate(audios)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        sf.write(tmp.name, normalize_audio(final), model.sr)
        return tmp.name, "ChatterboxTTS cloning completed."

    # COQUI XTTSv2
    if engine == "Coqui XTTSv2":
        if not ref_audio_path or not os.path.isfile(ref_audio_path):
            return None, "XTTSv2 requires reference audio."

        try:
            model = load_xtts()
            out_path = os.path.join(os.getcwd(), f"xtts_output_{language}.wav")
            model.tts_to_file(text=text, speaker_wav=ref_audio_path,
                              language=language, file_path=out_path)

            # Fix playback rate to natural speech
            import librosa
            y, sr = librosa.load(out_path, sr=None)
            if sr > 26000:
                # XTTS often exports at 48000 Hz, resample to natural 22050 Hz
                y = librosa.resample(y, orig_sr=sr, target_sr=22050)
                sr = 22050

            # Apply user pitch/tempo
            if pitch_shift != 0:
                y = librosa.effects.pitch_shift(y, sr, n_steps=pitch_shift)
            if tempo_rate != 1.0:
                y = librosa.effects.time_stretch(y, rate=tempo_rate)

            y = normalize_audio(y)
            sf.write(out_path, y, sr, subtype="PCM_16")

            return out_path, f"XTTSv2 ({language}) generated successfully at natural speed."
        except Exception as e:
            return None, f"XTTSv2 generation failed: {e}"

    return None, "Invalid engine."

# -------------------- GRADIO UI --------------------
with gr.Blocks(
    title="Unified Voice Cloning Studio",
    css="""
        .gradio-container {
            max-width: 900px !important;
            margin: auto !important;
            background-color: #b57edc !important;
            color: #000000 !important;
        }
        .gradio-container * {
            color: #000000 !important;
        }
        button.primary {
            background-color: #28a745 !important;
            color: white !important;
            border: none !important;
        }
        button.primary:hover {
            background-color: #218838 !important;
        }
        input, textarea, select, .wrap.svelte-1ipelgc {
            background-color: rgba(255, 255, 255, 0.85) !important;
            color: #000000 !important;
        }
        label, p, h1, h2, h3 {
            color: #000000 !important;
        }

        /* Blue Sliders */
        input[type=range] {
            -webkit-appearance: none;
            appearance: none;
            width: 100%;
            height: 6px;
            border-radius: 3px;
            background: linear-gradient(to right, #007bff, #00aaff);
            outline: none;
        }

        input[type=range]::-webkit-slider-thumb {
            -webkit-appearance: none;
            appearance: none;
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background: #007bff;
            cursor: pointer;
            box-shadow: 0 0 5px rgba(0, 123, 255, 0.6);
            transition: 0.2s;
        }

        input[type=range]::-webkit-slider-thumb:hover {
            background: #0056b3;
        }

        input[type=range]::-moz-range-thumb {
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background: #007bff;
            cursor: pointer;
            box-shadow: 0 0 5px rgba(0, 123, 255, 0.6);
            transition: 0.2s;
        }

        input[type=range]::-moz-range-thumb:hover {
            background: #0056b3;
        }
    """
) as demo:

    gr.Markdown(
        "<h2 style='text-align:center;'>Unified AI Voice Cloning & TTS Studio</h2>"
        "<p style='text-align:center;'>Coqui XTTSv2 + ChatterboxTTS + Edge-TTS — English & Telugu cloning</p>"
    )

    with gr.Row():
        engine = gr.Dropdown(["ChatterboxTTS", "Coqui XTTSv2", "Edge TTS"],
                             label="Select Engine", value="Coqui XTTSv2")
        voice_dropdown = gr.Dropdown(combined, label="Choose Voice", value=combined[0])
        language = gr.Dropdown(["en", "te"], label="Language (XTTS only)", value="en")

    text = gr.Textbox(label="Enter Text", placeholder="Type Telugu or English text here...", lines=6)
    ref_audio = gr.Audio(label="Reference Audio (upload .wav) — optional", type="filepath")

    with gr.Accordion("Voice Settings (Optional)", open=False):
        with gr.Row():
            exaggeration = gr.Slider(0.25, 2.0, value=0.8, step=0.05, label="Exaggeration (Chatterbox)")
            temperature = gr.Slider(0.05, 2.0, value=0.8, step=0.05, label="Temperature")
            cfg_weight = gr.Slider(0.0, 1.0, value=0.7, step=0.05, label="CFG Weight")
        with gr.Row():
            seed_num = gr.Number(value=0, label="Random Seed")
            pitch_shift = gr.Slider(-5.0, 5.0, value=0.0, step=0.5, label="Pitch Shift (semitones)")
            tempo_rate = gr.Slider(0.5, 1.5, value=1.0, step=0.05, label="Tempo Rate (speed)")

    run = gr.Button("Generate Voice", variant="primary")
    output_audio = gr.Audio(label="Output Audio", type="filepath")
    status = gr.Textbox(label="Status", interactive=False)

    run.click(
        generate_voice,
        inputs=[engine, voice_dropdown, text, ref_audio, language,
                exaggeration, temperature, cfg_weight, seed_num,
                pitch_shift, tempo_rate],
        outputs=[output_audio, status]
    )

if __name__ == "__main__":
    demo.queue().launch(share=False)
