# bible_rag.py
import os
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# -----------------------------
# Config
# -----------------------------
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "bible_csb"
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-5-mini"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set")

client = OpenAI(api_key=OPENAI_API_KEY)

# -----------------------------
# One-time DB bootstrap guard
# -----------------------------
_db_ready = False


def ensure_vector_db():
    """Ensure ChromaDB + collection exists and has data (run once)."""
    global _db_ready
    if _db_ready:
        return

    os.makedirs(CHROMA_DIR, exist_ok=True)

    chroma_client = chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False)
    )

    collections = {c.name for c in chroma_client.list_collections()}

    if COLLECTION_NAME not in collections:
        import ingest_bible
        ingest_bible.ingest_bible()
    else:
        collection = chroma_client.get_collection(COLLECTION_NAME)
        if collection.count() == 0:
            import ingest_bible
            ingest_bible.ingest_bible()

    _db_ready = True


# -----------------------------
# Bible relevance classifier
# -----------------------------
def is_bible_related(question: str) -> bool:
    prompt = f"""
Determine if the following question is related to the Bible,
Christian theology, biblical history, or moral teachings.

Question: "{question}"

Answer only YES or NO.
"""

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )

    return "YES" in resp.choices[0].message.content.upper()


# -----------------------------
# RAG Answer Generator
# -----------------------------
def generate_bible_answer(question: str, chat_history: list) -> str:
    ensure_vector_db()

    # Reject non-bible questions
    # if not is_bible_related(question):
    #     return (
    #         "I’m designed to answer questions related to the Bible "
    #         "and Christian study."
    #     )

    chroma_client = chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False)
    )

    collection = chroma_client.get_collection(COLLECTION_NAME)

    query_embedding = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=question
    ).data[0].embedding

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )

    if not results["documents"] or not results["documents"][0]:
        return fallback_answer(question)

    docs = results["documents"][0]
    metas = results.get("metadatas", [[]])[0]

    context = "\n\n".join(docs)

    prompt = f"""
Answer the question strictly using the context below.
If the answer cannot be found, respond with NOT_FOUND.

Context:
{context}

Question:
{question}
"""

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )

    answer = resp.choices[0].message.content.strip()

    if "NOT_FOUND" in answer:
        return fallback_answer(question)

    # Append citations
    citations = []
    for m in metas:
        page = m.get("pdf_page")
        if page:
            citations.append(f"Bible.pdf — Page {page}")

    if citations:
        citations = list(dict.fromkeys(citations))  # dedupe
        answer += "\n\n📚 **Sources:**\n" + "\n".join(
            f"- {c}" for c in citations
        )

    return answer


# -----------------------------
# Fallback (LLM-only)
# -----------------------------
def fallback_answer(question: str) -> str:
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": question}],
    )

    return (
        "⚠️ *This response is generated using general AI knowledge and may not "
        "directly reference a specific Bible passage. Please consult the Bible "
        "for authoritative study.*\n\n"
        + resp.choices[0].message.content.strip()
    )
