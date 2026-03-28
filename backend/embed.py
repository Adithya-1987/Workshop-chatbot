from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json
import os
import pickle

# ── Constants ────────────────────────────────────────────────────────────────
CHUNKS_PATH = "data/chunks.json"
FAISS_INDEX_PATH = "vectorstore/index.faiss"
CHUNKS_PKL_PATH = "vectorstore/chunks.pkl"
MODEL_NAME = "all-MiniLM-L6-v2"


# Loads chunk strings from the JSON file produced by ingest.py
def load_chunks(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        print(f"[embed] Loaded {len(chunks)} chunk(s) from '{path}'.")
        return chunks
    except FileNotFoundError:
        print(
            f"[embed] ERROR: File not found at '{path}'. "
            "Please run ingest.py first to generate the chunks."
        )
        return []


# Downloads and loads the SentenceTransformer embedding model
def load_embedding_model(model_name):
    try:
        print(f"[embed] Loading embedding model '{model_name}' (may take a moment on first run)...")
        model = SentenceTransformer(model_name)
        print(f"[embed] Model loaded successfully.")
        return model
    except Exception as e:
        print(f"[embed] ERROR loading model — {type(e).__name__}: {e}")
        return None


# Encodes all chunks into normalized float32 embeddings using the loaded model
def generate_embeddings(model, chunks):
    embeddings = model.encode(
        chunks,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = embeddings.astype(np.float32)
    print(f"[embed] Embeddings shape: {embeddings.shape}")
    return embeddings


# Builds a FAISS IndexFlatIP (inner product) index from the normalized embeddings
def build_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    print(f"[embed] FAISS index built. Vectors stored: {index.ntotal}")
    return index


# Persists the FAISS index and chunks list to disk and verifies the saved files
def save_artifacts(index, chunks):
    os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(CHUNKS_PKL_PATH), exist_ok=True)

    faiss.write_index(index, FAISS_INDEX_PATH)
    print(f"[embed] FAISS index saved to '{FAISS_INDEX_PATH}'.")

    with open(CHUNKS_PKL_PATH, "wb") as f:
        pickle.dump(chunks, f)
    print(f"[embed] Chunks list saved to '{CHUNKS_PKL_PATH}'.")

    for path, label in [(FAISS_INDEX_PATH, "FAISS index"), (CHUNKS_PKL_PATH, "Chunks pkl")]:
        if os.path.exists(path):
            size_kb = os.path.getsize(path) / 1024
            print(f"[embed] ✓ {label} verified — {size_kb:.1f} KB at '{path}'.")
        else:
            print(f"[embed] WARNING: {label} file not found after saving — '{path}'.")


# Orchestrates the full embedding pipeline and runs a test retrieval query at the end
def main():
    try:
        print("[embed] Starting embedding pipeline...")

        chunks = load_chunks(CHUNKS_PATH)
        if not chunks:
            return

        model = load_embedding_model(MODEL_NAME)
        if model is None:
            return

        print("[embed] Generating embeddings...")
        embeddings = generate_embeddings(model, chunks)

        print("[embed] Building FAISS index...")
        index = build_faiss_index(embeddings)

        print("[embed] Saving artifacts to disk...")
        save_artifacts(index, chunks)

        # ── Test retrieval ────────────────────────────────────────────────
        print("\n[embed] Running test retrieval query...")
        test_query = "what is workshop carnival"
        query_vector = model.encode(
            [test_query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32).reshape(1, -1)

        distances, indices = index.search(query_vector, k=3)
        print(f"[embed] Top-3 results for query: '{test_query}'\n")
        for rank, idx in enumerate(indices[0], start=1):
            print(f"── Result {rank} (score: {distances[0][rank - 1]:.4f}) ──")
            print(chunks[idx])
            print()

        print("[embed] Embedding pipeline complete.")

    except Exception as e:
        print(f"[embed] ERROR — {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
