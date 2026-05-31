import os
import pickle
import librosa
import torch
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(BASE_DIR, "test_audio")
WHISPER_PATH = os.path.join(BASE_DIR, "models", "whisper-urdu-model")
DB_PATH = os.path.join(BASE_DIR, "models", "whisper_database.pkl")

print("🧠 Loading local fine-tuned Urdu Whisper weights...")
processor = AutoProcessor.from_pretrained(WHISPER_PATH)
whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(WHISPER_PATH)
whisper_model.eval()

print("📥 Loading Multilingual Text Embedding Model...")
encoder_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

database = []
audio_files = sorted([f for f in os.listdir(AUDIO_DIR) if f.endswith(('.ogg', '.wav', '.mp3', '.opus'))])

print(f"\n🚀 Found {len(audio_files)} audio entries. Compiling semantic hybrid database...")
for filename in audio_files:
    file_path = os.path.join(AUDIO_DIR, filename)
    try:
        # 1. Load the raw audio asset
        audio_array, sr = librosa.load(file_path, sr=16000, duration=30.0)
        
        # 2. Transcribe raw audio to text using Whisper
        input_features = processor(audio_array, sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            predicted_ids = whisper_model.generate(
                input_features,
                language="urdu",
                task="transcribe",
                num_beams=1,
                do_sample=False
            )
        transcript_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
        
        # 3. Generate the 384-dimensional vector fingerprint from the text transcript
        # We convert it to a standard Python list format so pickle can serialize it smoothly
        text_vector = encoder_model.encode(transcript_text).tolist()
        
        # 4. Pack text strings and numerical vectors into your registry object
        database.append({
            "filename": filename,
            "transcript": transcript_text,
            "vector": text_vector
        })
        print(f"   ✅ Indexed {filename}:")
        print(f"      Text: \"{transcript_text}\"")
        print(f"      Vector Array: Compiled [384 numerical features]")
    except Exception as e:
        print(f"   ❌ Error processing {filename}: {e}")

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
with open(DB_PATH, "wb") as f:
    pickle.dump(database, f)

print(f"\n📦 Success! Generated semantic text-vector database file safely at: {DB_PATH}")