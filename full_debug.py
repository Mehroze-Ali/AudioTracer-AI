import os
import pickle
import numpy as np
import torch
import laion_clap

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "models", "vector_database.pkl")
WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "asli_awaz_weights.pth")
AUDIO_DIR = os.path.join(BASE_DIR, "test_audio")

print("🛠️ RUNNING END-TO-END PIPELINE SYSTEM AUDIT...")
print("=" * 60)

# 1. PROFILE SKIPPED WEIGHTS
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
            
    info = model.model.load_state_dict(clean_state_dict, strict=False)
    
    print(f"\n🔎 ANALYSIS OF SCRIPT DISCONNECTS:")
    print(f"   - Successfully Engaged Keys: {len(clean_state_dict) - len(info.unexpected_keys)}")
    print(f"   - Skipped/Unexpected Keys Count: {len(info.unexpected_keys)}")
    if info.unexpected_keys:
        print("\n📋 FIRST 5 SKIPPED NEURAL LAYERS (THE CULPRITS):")
        for key in list(info.unexpected_keys)[:5]:
            print(f"     ⚠️ {key}")
            
# 2. AUDIO INTEGRITY CHECK (Is the audio encoder actually reading waveforms?)
print("\n🔊 DEEP AUDIO ENCODER VALIDATION:")
print("-" * 60)
audio_files = [f for f in os.listdir(AUDIO_DIR) if f.endswith(('.ogg', '.wav', '.mp3'))]
if audio_files:
    import librosa
    wave, _ = librosa.load(os.path.join(AUDIO_DIR, audio_files[0]), sr=48000)
    
    # Generate embedding for real file vs pure silence (all zeros)
    with torch.no_grad():
        real_emb = model.get_audio_embedding_from_data(x=wave.reshape(1, -1), use_tensor=False).flatten()
        silent_wave = np.zeros_like(wave)
        silent_emb = model.get_audio_embedding_from_data(x=silent_wave.reshape(1, -1), use_tensor=False).flatten()
        
    real_emb /= np.linalg.norm(real_emb)
    silent_emb /= np.linalg.norm(silent_emb)
    
    audio_variance = float(np.dot(real_emb, silent_emb))
    print(f"   - Similarity between your audio file and pure silence: {audio_variance:.4f}")
    if audio_variance > 0.95:
        print("   🚨 ALERT: Audio encoder is ignoring waveform data! It outputs the same data for silence.")
    else:
        print("   ✅ Audio encoder is reading physical sound waves correctly.")

# 3. TEXT TOKENIZER DEEP INSPECTION
print("\n📝 TEXT TOKENIZER ALIGNMENT CHECK:")
print("-" * 60)
try:
    # Test if the default RoBERTa model tokenizer is mangling Urdu strings into unknown tokens
    sample_text = "ڈاکٹر"
    encoded = model.tokenizer(sample_text)
    print(f"   - Raw Input: '{sample_text}'")
    print(f"   - Tokens Generated: {encoded['input_ids']}")
    
    # Check for [UNK] tokens (usually ID 3)
    if 3 in encoded['input_ids']:
        print("   🚨 ALERT: Tokenizer cannot read Urdu script natively (Outputs Unknown Tokens).")
    else:
        print("   ✅ Tokenizer generated unique byte/character sequences safely.")
except Exception as e:
    print(f"   ❌ Tokenizer check crashed: {e}")