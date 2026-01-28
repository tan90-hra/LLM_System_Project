import os
from typing import List, Optional
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from src.utils.config import Config

class VectorStoreManager:
    def __init__(self, collection_name: str = "rag_collection", persist_directory: str = None):
        persist_directory = persist_directory or Config.CHROMA_DB_DIR
        
        # Determine Embedding Model
        # If the model name contains "embedding" and we are using a custom base url (like DeepSeek), 
        # it's safer to default to local HuggingFace embeddings to avoid API errors,
        # unless the user explicitly configured an OpenAI-compatible embedding service.
        # For this setup, we will default to Local HuggingFace to ensure it works without an OpenAI Key.
        
        print("Initializing Embeddings (using local HuggingFace model to save costs/avoid API issues)...")
        # Uses a small, fast local model (all-MiniLM-L6-v2)
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # If you WANT to use OpenAI embeddings, uncomment below and comment out the above line:
        # self.embeddings = OpenAIEmbeddings(
        #     model=Config.EMBEDDING_MODEL,
        #     api_key=Config.API_KEY,
        #     base_url=Config.BASE_URL
        # )

        self.collection_name = collection_name
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=persist_directory
        )

    def add_documents(self, documents: List[Document]):
        """Add documents to the vector store."""
        self.vector_store.add_documents(documents)
        print(f"Added {len(documents)} documents to {self.collection_name}")

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Perform semantic search."""
        return self.vector_store.similarity_search(query, k=k)

    def as_retriever(self):
        return self.vector_store.as_retriever()
    
    @property
    def count(self) -> int:
        """Return the number of documents in the collection."""
        # Chroma's underlying collection object usually has a .count() method
        try:
            return self.vector_store._collection.count()
        except Exception:
            # Fallback if internal API changes, though _collection is standard in current Chroma
            return 0
