from google import genai
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import numpy as np
import os
from dotenv import load_dotenv

# ── Constants ────────────────────────────────────────────────────────────────
FAISS_INDEX_PATH = "vectorstore/index.faiss"
CHUNKS_PKL_PATH  = "vectorstore/chunks.pkl"
MODEL_NAME       = "all-MiniLM-L6-v2"
GEMINI_MODEL     = "gemini-2.5-flash"
TOP_K            = 4
MIN_SCORE        = 0.25

# ── Startup loading (runs at import time) ────────────────────────────────────
load_dotenv()

print("[rag] Loading Gemini client...")
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
print("[rag] Gemini client ready.")

print(f"[rag] Loading embedding model '{MODEL_NAME}'...")
embed_model = SentenceTransformer(MODEL_NAME)
print("[rag] Embedding model ready.")

print(f"[rag] Loading FAISS index from '{FAISS_INDEX_PATH}'...")
index = faiss.read_index(FAISS_INDEX_PATH)
print(f"[rag] FAISS index loaded — {index.ntotal} vectors.")

print(f"[rag] Loading chunks from '{CHUNKS_PKL_PATH}'...")
with open(CHUNKS_PKL_PATH, "rb") as _f:
    chunks = pickle.load(_f)
print(f"[rag] Chunks loaded — {len(chunks)} chunk(s).")


# Encodes the query and retrieves the top-K most relevant chunks above MIN_SCORE
def retrieve(query: str) -> list[str]:
    query_vector = embed_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32).reshape(1, -1)

    scores, indices = index.search(query_vector, TOP_K)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if score >= MIN_SCORE:
            results.append((score, chunks[idx]))

    print(f"[rag] Retrieved {len(results)} chunk(s) above MIN_SCORE={MIN_SCORE}.")
    for i, (score, _) in enumerate(results):
        print(f"[rag]   Chunk {i + 1}: score={score:.4f}")

    return [chunk for _, chunk in results]


# Builds the full Gemini prompt by injecting retrieved context and the student's question
def build_prompt(query: str, context_chunks: list[str]) -> str:
    joined_context = "\n\n---\n\n".join(context_chunks)
    return (
        "You are a helpful assistant for Workshop Carnival 2.0, organized by CIE at\n"
        "MLR Institute of Technology.\n\n"
        "Use ONLY the information provided in the CONTEXT below to answer the question.\n"
        "Rules you must follow:\n"
        "- If the answer is clearly in the context, answer it directly and helpfully\n"
        "- If the answer is partially in the context, share what you know and say the\n"
        "  rest may need coordinator confirmation\n"
        "- If the answer is NOT in the context at all, say exactly:\n"
        '  "I don\'t have specific information about that. Please contact the Workshop\n'
        '  Carnival coordinators directly for accurate details."\n'
        "- Never make up domain names, dates, fees, or any specific facts\n"
        "- Be friendly and encouraging — most users are students\n\n"
        f"CONTEXT:\n{joined_context}\n\n"
        f"STUDENT QUESTION: {query}\n\n"
        "ANSWER:"
    )


# Calls the Gemini API and returns its text response, or a safe fallback string on failure
def generate_answer(prompt: str) -> str:
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        return response.text
    except Exception as e:
        print(f"[rag] Gemini API error — {type(e).__name__}: {e}")
        return "I'm having trouble connecting right now. Please try again in a moment."


# Public entrypoint: orchestrates retrieve → build_prompt → generate_answer for FastAPI
def answer(query: str) -> str:
    try:
        retrieved_chunks = retrieve(query)

        if not retrieved_chunks:
            fallback_prompt = (
                "You are a helpful assistant. The user is attending Workshop Carnival 2.0, "
                "a tech workshop event at MLR Institute of Technology.\n\n"
                "Their question is not specifically about the event, so answer it using your general knowledge. "
                "Be helpful, friendly and concise.\n\n"
                "IMPORTANT: Do NOT make up any specific details about Workshop Carnival 2.0 like dates, fees, "
                "or domain names. Only answer the general part of the question.\n\n"
                f"QUESTION: {query}\n\n"
                "ANSWER:"
            )
            return generate_answer(fallback_prompt)

        prompt = build_prompt(query, retrieved_chunks)
        return generate_answer(prompt)

    except Exception as e:
        print(f"[rag] Unexpected error in answer() — {type(e).__name__}: {e}")
        return "Something went wrong on my end. Please try again."


# ── Manual test block ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_queries = [
        "What is Workshop Carnival?",
        "Can a beginner with no coding experience attend?",
        "What domains are available?",
        "What is the weather today?",
    ]
    for q in test_queries:
        print(f"\n{'=' * 50}")
        print(f"Q: {q}")
        print(f"A: {answer(q)}")
