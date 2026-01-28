import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # API Config
    API_KEY = os.getenv("OPENAI_API_KEY")
    BASE_URL = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    
    # Model Config
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    
    # RAG Config
    CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
