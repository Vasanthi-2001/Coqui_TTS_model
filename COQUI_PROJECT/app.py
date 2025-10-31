# app.py
# -*- coding: utf-8 -*-
import os
import torch
import gradio as gr
import asyncio
import tempfile
import json
import edge_tts
import numpy as np
import soundfile as sf
import warnings
from chatterbox.tts import ChatterboxTTS
from TTS.api import TTS as CoquiTTS

warnings.filterwarnings("ignore")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load voice lists
with open("voices/male.json", "r", encoding="utf-8") as f:
    MALE_VOICES = json.load(f)
with open("voices/female.json", "r", encoding="utf-8") as f:
    FEMALE_VOICES = json.load(f)

# ---------- EDGE TTS ----------
async def tts_edge_async(text, voice="te-IN-MohanNeural"):
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    await edge_tts.Communicate(text, voice).save(temp.name)
    return temp.name

def tts_edge(text, voice="te-IN-MohanNeural"):
    return asyncio.run(tts_edge_async(text, voice))

# ---------- Generate Voice ----------
def generate_voice(engine, text, voice_type, voice_name, ref_audio, language):
    if not text.strip():
        return None, "Please enter text."

    if engine == "Edge TTS":
        voice = MALE_VOICES[voice_name] if voice_type == "Male" else FEMALE_VOICES[voice_name]
        path = tts_edge(text, voice)
        return path, f"Edge-TTS generated with {voice_name} ({voice_type})."

    return None, "Only Edge TTS supports direct voice selection currently."

# ---------- Interface ----------
with gr.Blocks(css="static/style.css", title="AI Voice Studio") as demo:
    gr.HTML(open("templates/index.html").read())

    engine = gr.Dropdown(["Edge TTS", "ChatterboxTTS", "Coqui XTTSv2"], label="Select Engine", value="Edge TTS")
    voice_type = gr.Radio(["Male", "Female"], label="Voice Type", value="Male")

    voice_name = gr.Dropdown(list(MALE_VOICES.keys()), label="Select Voice")
    text = gr.Textbox(label="Enter Text", placeholder="Type Telugu or English text...", lines=5)
    language = gr.Dropdown(["te", "en"], label="Language", value="te")
    ref_audio = gr.Audio(label="Reference Audio (optional)", type="filepath")

    output_audio = gr.Audio(label="Output Audio", type="filepath")
    status = gr.Textbox(label="Status", interactive=False)
    run = gr.Button("Generate Voice")

    def update_voices(selected):
        return gr.update(choices=list(MALE_VOICES.keys()) if selected == "Male" else list(FEMALE_VOICES.keys()))

    voice_type.change(fn=update_voices, inputs=voice_type, outputs=voice_name)

    run.click(fn=generate_voice,
              inputs=[engine, text, voice_type, voice_name, ref_audio, language],
              outputs=[output_audio, status])

if __name__ == "__main__":
    demo.launch(share=True)
