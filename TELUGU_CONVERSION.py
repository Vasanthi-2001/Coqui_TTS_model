# -*- coding: utf-8 -*-
"""
Multilingual Voice Cloning (Telugu, Hindi, English)
Author: Vassu
Description: Converts text to speech using Coqui XTTSv2 without Hugging Face login.
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="librosa")

import gradio as gr
from TTS.api import TTS
import torch

# -------------------- Fix for PyTorch 2.6+ --------------------
# Prevents pickle loading errors for XTTSv2 configs
torch.serialization.add_safe_globals([
    __import__("TTS.tts.configs.xtts_config", fromlist=["XttsConfig"]).XttsConfig,
    __import__("TTS.tts.models.xtts", fromlist=["Xtts"]).Xtts,
])

# -------------------- Load Model --------------------
# This will automatically download the model if not present locally
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=False, gpu=False)

# -------------------- TTS Conversion Function --------------------
def text_to_speech(text, language, voice_sample):
    try:
        if not text.strip():
            return "Please enter some text.", None
        
        output_path = "output.wav"

        # Perform voice cloning
        tts.tts_to_file(
            text=text,
            file_path=output_path,
            speaker_wav=voice_sample,
            language=language
        )
        return f"Speech generated successfully in {language.upper()}", output_path
    
    except Exception as e:
        return f"Error: {str(e)}", None


# -------------------- Gradio UI --------------------
language_options = {
    "Telugu": "te",
    "Hindi": "hi",
    "English": "en"
}

demo = gr.Interface(
    fn=text_to_speech,
    inputs=[
        gr.Textbox(label="Enter Text (Telugu / Hindi / English)"),
        gr.Radio(choices=list(language_options.keys()), value="English", label="Select Language"),
        gr.Audio(source="upload", type="filepath", label="Upload Voice Reference (for cloning)")
    ],
    outputs=[
        gr.Textbox(label="Status"),
        gr.Audio(label="Generated Speech")
    ],
    title="Multilingual Voice Cloning (Telugu, Hindi, English)",
    description="Generate natural speech in Telugu, Hindi, or English using Coqui XTTSv2 without Hugging Face account.",
    allow_flagging="never"
)

demo.launch()
