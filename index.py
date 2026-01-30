import os
import requests
from dotenv import load_dotenv
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document

load_dotenv()

BYTEZ_KEY = os.getenv("BYTEZ_KEY")
EMBED_URL = os.getenv("BYTEZ_EMBED_URL")

pdf_path = Path(__file__).parent / "nodejs.pdf"

# Load PDF
loader = PyPDFLoader(str(pdf_path))
docs = loader.load()

# Split text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=400
)

# Prepare chunks
all_chunks = []

for page in docs:
    pieces = splitter.split_text(page.page_content)
    for piece in pieces:
        all_chunks.append(Document(page_content=piece, metadata=page.metadata))

print(f"Total chunks: {len(all_chunks)}")

# Function to get Bytez embedding
def get_embedding(text):
    headers = {
        "Authorization": f"Bearer {BYTEZ_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "text-embedding-3-small",  # recommended free model from Bytez
        "input": text
    }
    response = requests.post(EMBED_URL, json=payload, headers=headers)
    response.raise_for_status()
    data = response.json()

    # Bytez returns like: {"data":[{"embedding":[...]}],...}
    return data["data"][0]["embedding"]

# Build list of vectors
vector_docs = []

for idx, doc in enumerate(all_chunks):
    emb = get_embedding(doc.page_content)
    vector_docs.append(Document(page_content=doc.page_content,
                                metadata={**doc.metadata, "embedding": emb}))

print("Embeddings generated successfully")

# Store in Qdrant
vector_store = QdrantVectorStore.from_documents(
    documents=vector_docs,
    embedding=None,  # already embedded
    url="http://localhost:6333",
    collection_name="learning_rag",
    force_recreate=True
)

print("Indexing completed with Bytez embeddings!")
