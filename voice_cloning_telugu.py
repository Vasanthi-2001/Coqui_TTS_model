from TTS.api import TTS
import torch, soundfile as sf

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load XTTS multilingual model
tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=False).to(device)

# Telugu text example
telugu_text = "నమస్తే, ఇది సహజమైన తెలుగు స్వరం కలిగిన వాయిస్ క్లోనింగ్ ఉదాహరణ."

# Reference voice sample (your own .wav)
ref_audio = "ref_voice.wav"

# Output file
tts.tts_to_file(text=telugu_text, speaker_wav=ref_audio, language="te", file_path="telugu_output.wav")

print(" Telugu audio generated successfully: telugu_output.wav")
