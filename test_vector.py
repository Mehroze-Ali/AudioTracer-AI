# test_vector.py
from sentence_transformers import SentenceTransformer

print("📥 Initializing Multilingual Text Embedding Model...")
# This will download the 471MB model automatically on the first run
encoder_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

print("✨ Testing vector transformation on Urdu strings...")
test_text = "میرا نام مہروز علی ہے"
vector_shape = encoder_model.encode(test_text)

print(f"✅ Success! Your text was converted into a vector matrix with dimensions: {vector_shape.shape}")