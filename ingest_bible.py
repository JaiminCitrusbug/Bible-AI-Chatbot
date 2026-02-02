import os
import re
from PyPDF2 import PdfReader
from dotenv import load_dotenv
import chromadb
from chromadb.config import Settings
from openai import OpenAI

load_dotenv()

PDF_PATH = os.path.join(
    os.getenv("PDF_FOLDER", "C:\\Users\\Jaymin Citrusbug\\Desktop\\Bible-AI-Chatbot\\pdfs"),
    "Bible.pdf"
)

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "bible_csb"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is not set")

client = OpenAI(api_key=OPENAI_API_KEY)


def get_embedding(text: str):
    return client.embeddings.create(
        model="text-embedding-3-small",
        input=text if text else " "
    ).data[0].embedding


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def ingest_bible():
    print("📖 Starting Bible ingestion...")

    # ✅ Ensure DB directory exists
    os.makedirs(CHROMA_DIR, exist_ok=True)

    # ✅ MUST use PersistentClient
    chroma_client = chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False)
    )

    existing = [c.name for c in chroma_client.list_collections()]
    if COLLECTION_NAME in existing:
        chroma_client.delete_collection(COLLECTION_NAME)

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    reader = PdfReader(PDF_PATH)
    doc_id = 0

    for page_index, page in enumerate(reader.pages):
        text = page.extract_text()
        if not text or len(text.strip()) < 50:
            continue

        cleaned = clean_text(text)
        embedding = get_embedding(cleaned)

        collection.add(
            ids=[f"page_{doc_id}"],
            documents=[cleaned],
            embeddings=[embedding],
            metadatas=[{
                "content_type": "bible",
                "translation": "CSB",
                "source": "Bible.pdf",
                "pdf_page": page_index + 1
            }]
        )

        doc_id += 1
        if doc_id % 50 == 0:
            print(f"✔ Ingested {doc_id} pages...")

    print("✅ Bible ingestion completed.")
    print(f"📦 Total pages ingested: {doc_id}")
    print(f"📁 DB path: {os.path.abspath(CHROMA_DIR)}")


if __name__ == "__main__":
    ingest_bible()

    print("✅ Bible ingestion completed.")