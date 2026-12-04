import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

FAISS_DIR = "faiss_index"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )


def build_vector_store(transcript: str, embeddings=None) -> FAISS:
    """Split the transcript into chunks, embed them and build a FAISS index.

    A brand-new index is created on every call, so a new video never
    mixes with chunks from a previous video. The index is also saved to
    disk (FAISS_DIR) so it can be reloaded with load_vector_store().
    """
    print("Building FAISS vector store")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_text(transcript)

    docs = [
        Document(page_content=chunk, metadata={"chunk_index": i})
        for i, chunk in enumerate(chunks)
    ]

    embeddings = embeddings or get_embeddings()
    vector_store = FAISS.from_documents(docs, embeddings)
    vector_store.save_local(FAISS_DIR)

    return vector_store


def load_vector_store(embeddings=None) -> FAISS:
    """Load the most recently saved FAISS index from disk."""
    if not os.path.isdir(FAISS_DIR):
        raise FileNotFoundError(
            f"No saved FAISS index found in '{FAISS_DIR}'. Run a video through the pipeline first."
        )

    embeddings = embeddings or get_embeddings()
    # allow_dangerous_deserialization is required because FAISS metadata is
    # stored with pickle. Safe here since we only load an index this app wrote.
    return FAISS.load_local(
        FAISS_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def get_retriever(vector_store: FAISS, k: int = 4):
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
