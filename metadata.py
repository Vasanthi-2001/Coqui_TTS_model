import os
import pandas as pd

# Path to validated.tsv from Common Voice
validated_path = r"C:\Users\Admin\Desktop\TELUGU_VOICES\cv-corpus-22.0-2025-06-20\te\validated.tsv"
output_metadata = r"C:\Users\Admin\Desktop\TELUGU_VOICES\data\metadata.csv"

#  Create the output folder if it doesn't exist
os.makedirs(os.path.dirname(output_metadata), exist_ok=True)

# Read Common Voice metadata
df = pd.read_csv(validated_path, sep='\t')

# Prepare required columns
df = df[['path', 'sentence']]
df['path'] = df['path'].apply(lambda x: f"data/wav/{x.replace('.mp3', '.wav')}")
df.to_csv(output_metadata, index=False, header=False)
print(" metadata.csv created successfully!")
