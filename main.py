import os
from dotenv import load_dotenv
from src.rag.ingestion import IngestionPipeline
from src.rag.vector_store import VectorStoreManager
from src.agents.workflow import create_graph

# Load env vars
load_dotenv()

def setup_rag():
    print("Initializing RAG System...")
    
    vector_manager = VectorStoreManager()
    
    # Check if we need to ingest data
    doc_count = vector_manager.count
    print(f"Current Vector Store Count: {doc_count} chunks")
    
    # Simple check: if empty, ingest. 
    # Also allow user to force update if they added new files.
    force_update = False
    if doc_count > 0:
        print("\nData detected in Vector Store.")
        user_choice = input("Do you want to clear and re-ingest data? (y/n): ")
        if user_choice.lower() == 'y':
            force_update = True
            
    if doc_count == 0 or force_update:
        print("Ingesting data...")
        # If force updating, we might want to clear existing data first, 
        # but for simplicity in this demo, we'll just re-ingest (might verify duplicates in a real app)
        # Better approach for this demo: Delete the DB persistence and start over.
        
        if force_update:
            print("Clearing existing database...")
            # Close connection if possible or just warn (Chroma holds lock)
            # Since Chroma holds a lock, deleting files while running is risky.
            # We will rely on vector_manager.add_documents appending, or ask user to restart.
            print("Note: For a clean update, it's best to delete the 'chroma_db' folder manually and restart.")
            print("Attempting to append new data...")

        pipeline = IngestionPipeline()
        chunks = pipeline.load_and_chunk("./data")
        
        if chunks:
            vector_manager.add_documents(chunks)
        else:
            print("No data found in ./data to ingest.")
    else:
        print("Skipping ingestion.")

def main():
    # Setup
    setup_rag()
    
    # Initialize Agent
    app = create_graph()
    
    print("\n=== LLM Multi-Agent System Initialized ===")
    
    while True:
        try:
            print("\n" + "="*50)
            user_input = input("Enter your request (or 'q' to quit): ")
            
            if user_input.lower() in ['q', 'quit', 'exit']:
                print("Goodbye!")
                break
                
            if not user_input:
                continue
            
            print("\nProcessing...")
            # We need to clear previous state or handle it, but for simplicity here we just invoke fresh
            # In a real chat app, you'd maintain history.
            final_state = app.invoke({"input": user_input})
            
            print("\n=== Final Result ===")
            if "past_steps" in final_state and final_state["past_steps"]:
                # Only print the result of the last step to avoid redundancy
                _, last_result = final_state["past_steps"][-1]
                print(last_result)
            elif "response" in final_state:
                print(final_state["response"])
            else:
                print("No result produced.")
                
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError processing request: {e}")

if __name__ == "__main__":
    main()
