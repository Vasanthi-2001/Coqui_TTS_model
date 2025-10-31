import os
import subprocess

# Folder containing Telugu MP3 clips
input_dir = r"C:\Users\Admin\Desktop\TELUGU_VOICES\cv-corpus-22.0-2025-06-20\te\clips"
output_dir = r"C:\Users\Admin\Desktop\TELUGU_VOICES\data\wav"

# Create output folder if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Loop through all MP3 files
for file in os.listdir(input_dir):
    if file.endswith(".mp3"):
        input_path = os.path.join(input_dir, file)
        output_path = os.path.join(output_dir, file.replace(".mp3", ".wav"))
        # Convert using ffmpeg
        subprocess.run(["ffmpeg", "-i", input_path, "-ar", "22050", "-ac", "1", output_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print(" All MP3 files converted to WAV successfully!")
