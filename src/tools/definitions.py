from langchain_core.tools import tool
from src.rag.vector_store import VectorStoreManager
from src.rag.retriever import HybridRetriever

# Initialize RAG (Singleton pattern for simplicity in this demo)
vector_manager = VectorStoreManager()
# Note: In a real app, you'd load documents first to init the HybridRetriever correctly
retriever = HybridRetriever(vector_manager) 

@tool
def calculator(operation: str, a: float, b: float) -> float:
    """Perform basic arithmetic operations.
    operation: 'add', 'subtract', 'multiply', 'divide'
    """
    if operation == "add":
        return a + b
    elif operation == "subtract":
        return a - b
    elif operation == "multiply":
        return a * b
    elif operation == "divide":
        if b == 0:
            return "Error: Division by zero"
        return a / b
    return "Error: Unknown operation"

@tool
def rag_search(query: str) -> str:
    """Search the knowledge base for information."""
    docs = retriever.search(query)
    return "\n\n".join([d.page_content for d in docs])

def get_tools():
    return [calculator, rag_search]
