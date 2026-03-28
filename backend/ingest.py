import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json
import os
import re

# ── Constants ────────────────────────────────────────────────────────────────
PDF_PATH = "data/conversations.pdf"
CHUNKS_OUTPUT_PATH = "data/chunks.json"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80


# Opens the PDF and extracts raw text from every page that contains content
def extract_text_from_pdf(pdf_path):
    pages_with_text = []
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        print(f"[ingest] Found {total_pages} page(s) in PDF.")
        for page in pdf.pages:
            text = page.extract_text()
            if text and text.strip():
                pages_with_text.append(text)

    print(f"[ingest] {len(pages_with_text)} page(s) contained extractable text.")
    return "\n".join(pages_with_text)


# Cleans raw extracted text by removing noise like extra newlines, page numbers, and short lines
def clean_text(text):
    # Collapse more than 2 consecutive newlines into exactly 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    cleaned_lines = []
    for line in text.splitlines():
        line = line.strip()
        # Skip lines that are only digits (page numbers)
        if re.fullmatch(r"\d+", line):
            continue
        # Skip lines shorter than 3 characters
        if len(line) < 3:
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


# Splits cleaned text into overlapping chunks using LangChain's RecursiveCharacterTextSplitter
def split_into_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", "?", "!", " ", ""],
    )
    chunks = splitter.split_text(text)
    print(f"[ingest] Total chunks created: {len(chunks)}")
    return chunks


# Saves the list of chunks to a JSON file and prints a preview for quality verification
def save_chunks(chunks, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"[ingest] Saved {len(chunks)} chunk(s) to '{output_path}'.")
    print("\n── Preview: first 2 chunks ──────────────────────────────────────────")
    for i, chunk in enumerate(chunks[:2]):
        print(f"\n[Chunk {i + 1}]\n{chunk}")
    print("\n─────────────────────────────────────────────────────────────────────")


# Orchestrates the full ingestion pipeline: extract → clean → split → save
def main():
    try:
        print("[ingest] Starting ingestion pipeline...")

        print(f"[ingest] Extracting text from '{PDF_PATH}'...")
        raw_text = extract_text_from_pdf(PDF_PATH)

        print("[ingest] Cleaning extracted text...")
        cleaned = clean_text(raw_text)

        print("[ingest] Splitting text into chunks...")
        chunks = split_into_chunks(cleaned)

        print(f"[ingest] Saving chunks to '{CHUNKS_OUTPUT_PATH}'...")
        save_chunks(chunks, CHUNKS_OUTPUT_PATH)

        print("[ingest] Ingestion complete.")

    except FileNotFoundError:
        print(
            f"[ERROR] PDF not found at '{PDF_PATH}'. "
            "Please place your PDF in the data/ folder and try again."
        )
    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
