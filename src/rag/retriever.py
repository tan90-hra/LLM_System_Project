import langchain
try:
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    try:
        from langchain.retrievers.ensemble import EnsembleRetriever
    except ImportError:
        try:
            from langchain_community.retrievers import EnsembleRetriever
        except ImportError:
            try:
                from langchain_classic.retrievers.ensemble import EnsembleRetriever
            except ImportError:
                EnsembleRetriever = None

from langchain_community.retrievers import BM25Retriever
from typing import List
from langchain_core.documents import Document
from .vector_store import VectorStoreManager

class HybridRetriever:
    def __init__(self, vector_store_manager: VectorStoreManager, documents: List[Document] = None):
        self.vector_retriever = vector_store_manager.as_retriever()
        
        # BM25 requires documents to initialize. 
        # In a real system, you might load this from disk or maintain it separately.
        # For this demo, we assume documents are passed or we need a way to build it.
        if documents and EnsembleRetriever:
            self.bm25_retriever = BM25Retriever.from_documents(documents)
            self.bm25_retriever.k = 4
            
            self.ensemble_retriever = EnsembleRetriever(
                retrievers=[self.bm25_retriever, self.vector_retriever],
                weights=[0.5, 0.5]
            )
        else:
            if documents and not EnsembleRetriever:
                print("Warning: EnsembleRetriever not available. Falling back to Vector Search only.")
            self.ensemble_retriever = self.vector_retriever # Fallback to just vector if no docs for BM25 init

    def search(self, query: str) -> List[Document]:
        return self.ensemble_retriever.invoke(query)
