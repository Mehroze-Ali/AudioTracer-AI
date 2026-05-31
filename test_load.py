import os
import librosa

AUDIO_DIR = "test_audio"
files = os.listdir(AUDIO_DIR)
print(f"📁 Files found in test_audio folder: {files}")

if files:
    first_file = os.path.join(AUDIO_DIR, files[0])
    print(f"🔍 Attempting to decode first file: {first_file}")
    try:
        y, sr = librosa.load(first_file, sr=48000)
        print(f"✅ Success! Audio length: {len(y)} samples.")
    except Exception as e:
        print(f"❌ Audio Decode Error: {e}")