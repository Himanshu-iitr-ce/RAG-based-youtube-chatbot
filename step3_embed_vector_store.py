from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from step1_fetch_transcript import get_transcript
from step2_splitting_text import get_splitted_text
import chromadb
from pathlib import Path

load_dotenv()

embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
DB_Path = str(Path(__file__).resolve().parent/"chroma_db")

def get_documents (vid_id):
        transcript = get_transcript(vid_id)
        split_text = get_splitted_text(transcript)
        return split_text

def build_vector_store(vid_id):
    target_collection = f"vid_{vid_id}_db"
    client = chromadb.PersistentClient(path=DB_Path)
    try:
        count = client.get_collection(name=target_collection).count()
    except Exception:
        count = 0

    if count == 0:
        for col in client.list_collections():
            client.delete_collection(name=col.name)
        vector_store = Chroma(
                collection_name= target_collection,
                embedding_function = embedding_model,
                persist_directory=DB_Path
            )
        split_text = get_documents(vid_id)
        if not split_text:
            raise ValueError("No text chunks were returned from get_documents(). Check step1 and step2 return values.")
        vector_store.add_texts(texts=split_text)
        return vector_store
    else:
        vector_store = Chroma(
                        collection_name= target_collection,
                        embedding_function = embedding_model,
                        persist_directory=DB_Path
                    )
        return vector_store



