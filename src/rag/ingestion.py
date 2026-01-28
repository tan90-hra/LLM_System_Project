from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from typing import List
from langchain_core.documents import Document

class IngestionPipeline:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )

    def load_and_chunk(self, directory_path: str) -> List[Document]:
        # Explicitly set encoding to utf-8 to avoid Windows GBK decode errors
        loader = DirectoryLoader(
            directory_path, 
            glob="**/*.txt", 
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"}
        )
        documents = loader.load()
        chunks = self.text_splitter.split_documents(documents)
        print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
        return chunks

if __name__ == "__main__":
    # Example usage
    pipeline = IngestionPipeline()
    # chunks = pipeline.load_and_chunk("./data")
