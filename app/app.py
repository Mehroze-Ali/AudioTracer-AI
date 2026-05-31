import os
import pickle
import json
import urllib.request
import urllib.parse
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

st.set_page_config(layout="wide", page_title="AudioTracer-AI Hybrid Vector Engine")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "models", "whisper_database.pkl")
AUDIO_DIR = os.path.join(BASE_DIR, "test_audio")

@st.cache_resource
def load_assets():
    db = None
    if os.path.exists(DB_PATH):
        with open(DB_PATH, "rb") as f:
            db = pickle.load(f)
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    return db, model

database, encoder_model = load_assets()

def fetch_urdu_script(text):
    """Dynamically converts Roman Urdu/English typing into native Urdu script characters"""
    try:
        encoded = urllib.parse.quote(text.strip().lower())
        url = f"https://inputtools.google.com/request?text={encoded}&itc=ur-t-i0-und&num=1&cp=0&cs=1&ie=utf-8&oe=utf-8&app=test"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=2) as res:
            data = json.loads(res.read().decode('utf-8'))
            if data[0] == "SUCCESS":
                return data[1][0][1][0]
    except Exception:
        pass
    return text

st.title("🔊 AudioTracer-AI: Intelligent Hybrid Search Panel")
st.markdown("Combines precise text string containment with secondary semantic vector validation grids.")
st.markdown("---")

if database is None:
    st.error("Database registry file missing. Run 'python index_audio.py' from your terminal first.")
else:
    user_query = st.text_input("🎯 Search Voice Notes (English, Roman, or Urdu script):", 
                               placeholder="Type a word like doctor, bike, pareshan, salam...")

    if user_query:
        clean_query = user_query.strip().lower()
        
        # 1. Dynamically translate Roman query (e.g., 'pareshaan' -> 'پریشان')
        target_urdu = fetch_urdu_script(clean_query)
        st.markdown(f"🔍 **AI Transliteration Mapping:** Converted input to native script: **`{target_urdu}`**")
        
        # Encode the native Urdu script for accurate vector processing
        query_vector = encoder_model.encode(target_urdu)
        
        processed_results = []
        
        for item in database:
            transcript_text = item["transcript"]
            
            # 2. String Containment Shield (Check if translated Urdu text is inside transcript)
            is_exact_match = False
            if target_urdu in transcript_text or clean_query in transcript_text.lower():
                is_exact_match = True
            
            # 3. Vector Similarity Computation
            file_vector = np.array(item["vector"])
            dot_product = np.dot(query_vector, file_vector)
            norm_query = np.linalg.norm(query_vector)
            norm_file = np.linalg.norm(file_vector)
            base_score = dot_product / (norm_query * norm_file) if (norm_query * norm_file) > 0 else 0.0
            
            # Elevate matching score instantly if string containment passes
            final_score = max(0.98, float(base_score)) if is_exact_match else float(base_score)
            
            processed_results.append({
                "filename": item["filename"],
                "transcript": transcript_text,
                "score": final_score,
                "exact": is_exact_match
            })
            
        # Sort scores highest to lowest
        processed_results = sorted(processed_results, key=lambda x: x["score"], reverse=True)
        
        # Filter results using a strict confidence threshold (35% minimum for semantic vector fallbacks)
        top_matches = [r for r in processed_results if r["score"] >= 0.35 or r["exact"]]
        
        if not top_matches:
            st.warning("No contextually relevant audio traces found in database records.")
        else:
            # Display up to the top 3 best matching entries
            for idx, match in enumerate(top_matches[:3]):
                with st.container():
                    percentage = int(match["score"] * 100)
                    
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        if match["exact"]:
                            st.markdown(f"🟩 **Result #{idx+1}:** `{match['filename']}` ✨ **[EXACT MATCH FOUND]**")
                        else:
                            st.markdown(f"📁 **Result #{idx+1}:** `{match['filename']}`")
                    with col2:
                        st.markdown(f"📊 **Confidence:** `{percentage}%`")
                        
                    st.info(f"Transcript: \"{match['transcript']}\"")
                    
                    audio_path = os.path.join(AUDIO_DIR, match['filename'])
                    if os.path.exists(audio_path):
                        st.audio(audio_path)
                    else:
                        st.error("Audio clip file path could not be located.")
                st.markdown("---")