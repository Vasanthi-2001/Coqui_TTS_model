# -*- coding: utf-8 -*-
"""
Telugu Voice Cloning Script (XTTSv2)
Author: Vassu
Description:
  Generates natural Telugu speech using Coqui XTTSv2 and your own recorded reference voice.
  Works completely offline.
"""

import torch
from TTS.api import TTS

# ----------------------------------------------------
#  1. Model name: XTTSv2 (supports multilingual speech)
# ----------------------------------------------------
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

# ----------------------------------------------------
#  2. Telugu text you want to convert to speech
# ----------------------------------------------------
telugu_text = "హలో వాసు! ఇది తెలుగు వాయిస్ క్లోనింగ్ యొక్క సహజమైన నమూనా."

# ----------------------------------------------------
#  3. Path to your recorded reference voice (Telugu WAV file)
# ----------------------------------------------------
# Record 15–30 seconds of your own Telugu speech and save as reference.wav
reference_audio_path = "reference.wav"

# ----------------------------------------------------
#  4. Output file name
# ----------------------------------------------------
output_audio_path = "telugu_clone.wav"

# ----------------------------------------------------
#  5. Initialize and run TTS
# ----------------------------------------------------
print(" Loading XTTSv2 model...")
tts = TTS(model_name=MODEL_NAME, progress_bar=True, gpu=torch.cuda.is_available())

print(" Generating natural Telugu voice...")
tts.tts_to_file(
    text=telugu_text,
    speaker_wav=reference_audio_path,
    language="te",
    file_path=output_audio_path
)

print(f" Telugu speech generated successfully: {output_audio_path}")
