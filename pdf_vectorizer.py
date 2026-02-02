# pdf_vectorizer.py
import os
import uuid
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from chromadb.config import Settings
import PyPDF2
from typing import List
load_dotenv()

# OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# ChromaDB setup for PDF data
PDF_DB_PATH = os.getenv("PDF_DB_PATH", "./bible_pdf_chroma_db")
PDF_COLLECTION_NAME = os.getenv("PDF_COLLECTION_NAME", "bible_db_collection")

# PDF folder path
PDF_FOLDER = os.getenv("PDF_FOLDER", "C:\\Users\\Jaymin Citrusbug\\Desktop\\Bible-AI-Chatbot\\pdfs")

# Chunking settings
CHUNK_SIZE = 1000  # Characters per chunk
CHUNK_OVERLAP = 200  # Overlap between chunks

def create_embedding(text: str):
    """Generate an embedding vector for a given text."""
    if not text:
        text = " "  # avoid empty input to embeddings API
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding

def clean_metadata(metadata: dict) -> dict:
    """Remove None values from metadata dict. ChromaDB doesn't accept None values."""
    return {k: v for k, v in metadata.items() if v is not None and v != ""}

def extract_text_from_pdf(pdf_path: str) -> List[dict]:
    """
    Extract text from a PDF file, preserving page information.
    Returns a list of dictionaries with 'page_num' and 'text' keys.
    """
    pages_data = []
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page_num, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                if page_text:
                    pages_data.append({
                        'page_num': page_num + 1,  # 1-indexed page number
                        'text': page_text.strip()
                    })
    except Exception as e:
        print(f"⚠️  Error extracting text from {pdf_path}: {e}")
        return []
    return pages_data

def chunk_text_with_pages(pages_data: List[dict], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[dict]:
    """
    Split text into overlapping chunks while preserving page information.
    Returns a list of dictionaries with 'text', 'page_num', and 'char_start' keys.
    """
    chunks = []
    
    # Combine all pages into a single text with page markers
    full_text = ""
    page_boundaries = []  # Track where each page starts in the full text
    current_pos = 0
    
    for page_data in pages_data:
        page_boundaries.append({
            'page_num': page_data['page_num'],
            'start_pos': current_pos,
            'end_pos': current_pos + len(page_data['text'])
        })
        full_text += page_data['text'] + "\n\n"
        current_pos += len(page_data['text']) + 2  # +2 for "\n\n"
    
    if len(full_text) <= chunk_size:
        # Single chunk - determine which page(s) it spans
        if pages_data:
            page_nums = [p['page_num'] for p in pages_data]
            return [{
                'text': full_text.strip(),
                'page_num': min(page_nums),  # Primary page
                'char_start': 0
            }]
        return []
    
    start = 0
    while start < len(full_text):
        end = start + chunk_size
        
        # If this is not the last chunk, try to break at a sentence boundary
        if end < len(full_text):
            # Look for sentence endings within the last 200 characters
            sentence_endings = ['. ', '.\n', '! ', '!\n', '? ', '?\n']
            for i in range(end, max(start + chunk_size - 200, start), -1):
                if any(full_text[i:i+2] == ending for ending in sentence_endings):
                    end = i + 2
                    break
        
        chunk_text = full_text[start:end].strip()
        if chunk_text:
            # Determine which page this chunk belongs to
            chunk_page_num = None
            for boundary in page_boundaries:
                if boundary['start_pos'] <= start < boundary['end_pos']:
                    chunk_page_num = boundary['page_num']
                    break
            
            # If chunk spans multiple pages, use the starting page
            if chunk_page_num is None and page_boundaries:
                chunk_page_num = page_boundaries[0]['page_num']
            
            chunks.append({
                'text': chunk_text,
                'page_num': chunk_page_num,
                'char_start': start
            })
        
        # Move start position with overlap
        start = end - overlap
    
    return chunks

def process_pdf_file(pdf_path: str, collection) -> int:
    """
    Process a single PDF file and add its chunks to ChromaDB.
    Returns the number of chunks added.
    """
    pdf_name = os.path.basename(pdf_path)
    print(f"\n📄 Processing PDF: {pdf_name}")
    
    # Extract text from PDF with page information
    pages_data = extract_text_from_pdf(pdf_path)
    
    if not pages_data:
        print(f"   ⚠️  No text extracted from {pdf_name}, skipping...")
        return 0
    
    total_chars = sum(len(p['text']) for p in pages_data)
    print(f"   Extracted {total_chars} characters from {len(pages_data)} pages")
    
    # Chunk the text while preserving page information
    chunk_data = chunk_text_with_pages(pages_data, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"   Created {len(chunk_data)} chunks")
    
    # Prepare data for ChromaDB
    ids = []
    embeddings = []
    metadatas = []
    documents = []
    
    for i, chunk_info in enumerate(chunk_data):
        # Generate unique ID for each chunk
        chunk_id = f"pdf_{uuid.uuid4().hex[:12]}_{i}"
        
        # Create embedding
        embedding = create_embedding(chunk_info['text'])
        
        # Prepare metadata with page number for citation
        metadata = {
            "source_type": "pdf",
            "pdf_filename": pdf_name,
            "pdf_path": pdf_path,
            "page_num": str(chunk_info['page_num']) if chunk_info.get('page_num') else None,
            "chunk_index": str(i),
            "total_chunks": str(len(chunk_data)),
        }
        
        # Clean metadata
        metadata = clean_metadata(metadata)
        
        ids.append(chunk_id)
        embeddings.append(embedding)
        metadatas.append(metadata)
        documents.append(chunk_info['text'])
    
    # Add to ChromaDB in batches
    batch_size = 100
    total_batches = (len(ids) + batch_size - 1) // batch_size
    
    for i in range(0, len(ids), batch_size):
        batch_ids = ids[i:i + batch_size]
        batch_embeddings = embeddings[i:i + batch_size]
        batch_metadatas = metadatas[i:i + batch_size]
        batch_documents = documents[i:i + batch_size]
        
        collection.add(
            ids=batch_ids,
            embeddings=batch_embeddings,
            metadatas=batch_metadatas,
            documents=batch_documents
        )
    
    print(f"   ✅ Added {len(chunk_data)} chunks from {pdf_name} to ChromaDB")
    return len(chunk_data)

def vectorize_pdfs():
    """Vectorize all PDFs in the specified folder and add to ChromaDB."""
    # Get embedding dimension from OpenAI model
    print(f"Getting embedding dimension for model: {EMBEDDING_MODEL}")
    sample_embedding = create_embedding("sample")
    embedding_dimension = len(sample_embedding)
    print(f"✅ Embedding dimension: {embedding_dimension}")
    
    # Initialize ChromaDB client (persistent mode)
    os.makedirs(PDF_DB_PATH, exist_ok=True)
    
    chroma_client = chromadb.PersistentClient(
        path=PDF_DB_PATH,
        settings=Settings(anonymized_telemetry=False)
    )
    
    # Get or create collection for PDF data
    try:
        collection = chroma_client.get_collection(name=PDF_COLLECTION_NAME)
        print(f"✅ Collection '{PDF_COLLECTION_NAME}' already exists")
        current_count = collection.count()
        print(f"   Current document count: {current_count}")
    except Exception:
        # Collection doesn't exist, create it
        print(f"Creating ChromaDB collection: {PDF_COLLECTION_NAME}")
        collection = chroma_client.create_collection(
            name=PDF_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"✅ Collection {PDF_COLLECTION_NAME} created successfully!")
    
    # Check if PDF folder exists
    if not os.path.exists(PDF_FOLDER):
        raise FileNotFoundError(f"PDF folder not found: {PDF_FOLDER}")
    
    # Find all PDF files
    pdf_files = list(Path(PDF_FOLDER).glob("*.pdf"))
    
    if not pdf_files:
        print(f"⚠️  No PDF files found in {PDF_FOLDER}")
        return
    
    print(f"\n📁 Found {len(pdf_files)} PDF file(s) in {PDF_FOLDER}")
    
    total_chunks = 0
    processed_files = 0
    
    # Process each PDF
    for pdf_path in pdf_files:
        try:
            chunks_added = process_pdf_file(str(pdf_path), collection)
            total_chunks += chunks_added
            processed_files += 1
        except Exception as e:
            print(f"   ❌ Error processing {pdf_path.name}: {e}")
            continue
    
    # Final summary
    final_count = collection.count()
    print(f"\n✅ PDF vectorization complete!")
    print(f"   Processed {processed_files}/{len(pdf_files)} PDF files")
    print(f"   Total chunks added: {total_chunks}")
    print(f"   Total documents in collection: {final_count}")
    print(f"   Collection name: {PDF_COLLECTION_NAME}")
    print(f"   Database path: {os.path.abspath(PDF_DB_PATH)}")

if __name__ == "__main__":
    vectorize_pdfs()

