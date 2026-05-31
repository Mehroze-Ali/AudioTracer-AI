import os
import pickle
import numpy as np
import torch
import laion_clap

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "models", "vector_database.pkl")
WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "asli_awaz_weights.pth")

print("🔬 RUNNING SYSTEM CORE DATA AUDIT...")
print("=" * 60)

# 1. Load the Registry Database
if not os.path.exists(DB_PATH):
    print("❌ ERROR: models/vector_database.pkl does not exist.")
    exit()

with open(DB_PATH, "rb") as f:
    database = pickle.load(f)

print(f"📋 Loaded {len(database)} chunks from vector_database.pkl")

# 2. Re-initialize the Model Pipeline
try:
    model = laion_clap.CLAP_Module(enable_fusion=True)
    model.load_ckpt()
    if os.path.exists(WEIGHTS_PATH):
        raw_state_dict = torch.load(WEIGHTS_PATH, map_location="cpu")
        clean_state_dict = {}
        for k, v in raw_state_dict.items():
            if k.startswith("model."):
                clean_state_dict[k[6:]] = v
            else:
                clean_state_dict[k] = v
        model.model.load_state_dict(clean_state_dict, strict=False)
    model.model.eval()
    print("✅ AI Model Kernel successfully compiled.")
except Exception as e:
    print(f"❌ MODEL CAPTURE ERROR: {e}")
    exit()

# 3. TEST A: Text Encoder Identity Check (Are different words producing the same numbers?)
print("\n📝 TEST A: TEXT ENCODER VARIANCE AUDIT")
print("-" * 60)
words_to_test = ["ڈاکٹر", "پریشان", "اندر", "سلام"]
text_vectors = {}

for w in words_to_test:
    with torch.no_grad():
        emb = model.get_text_embedding([w], use_tensor=False).flatten()
    emb /= (np.linalg.norm(emb) + 1e-8)
    text_vectors[w] = emb

# Calculate similarity between the text vector of 'ڈاکٹر' and other words
base_word = words_to_test[0]
print(f"Comparing text vector of '{base_word}' against other text vectors:")
for w in words_to_test:
    similarity = float(np.dot(text_vectors[base_word], text_vectors[w]))
    print(f"   -> Sim('{base_word}' vs '{w}'): {similarity:.6f}")

# 4. TEST B: Audio Database Variance Check (Are your audio files unique?)
print("\n🔊 TEST B: AUDIO DATABASE VARIANCE AUDIT")
print("-" * 60)
audio_vectors = [chunk['vector'].flatten() for chunk in database]
norm_audio = [v / (np.linalg.norm(v) + 1e-8) for v in audio_vectors]

# Calculate cross-correlation matrix metrics
base_audio = norm_audio[0]
print(f"Comparing Chunk 0 ({database[0]['filename']}) against other saved chunks:")
for i in range(min(5, len(database))):
    similarity = float(np.dot(base_audio, norm_audio[i]))
    print(f"   -> Sim(Chunk 0 vs Chunk {i} - {database[i]['filename']}): {similarity:.6f}")

# 5. TEST C: Raw Match Space Distribution (What is winning before subtraction logic?)
print("\n📊 TEST C: RAW MATCH SPACE RANKING")
print("-" * 60)
for w in ["ڈاکٹر", "پریشان", "اندر"]:
    with torch.no_grad():
        t_emb = model.get_text_embedding([w], use_tensor=False).flatten()
    t_emb /= (np.linalg.norm(t_emb) + 1e-8)
    
    scores = []
    for idx, chunk in enumerate(database):
        a_vec = norm_audio[idx]
        scores.append((chunk['filename'], float(np.dot(t_emb, a_vec))))
    
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    print(f"Top match for '{w}': {scores[0][0]} with raw score {scores[0][1]:.4f}")