import streamlit as st
from step3_embed_vector_store import build_vector_store
from main import get_results
from pathlib import Path
import re


def get_id(url):
    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"
    match = re.search(pattern, url)
    return match.group(1) if match else "Incorrect URL"

st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="🎥")
st.title("🎥 Chat with Any YouTube Video")

DB_PATH = str(Path(__file__).resolve().parent/'chroma_db')

with st.sidebar:
    st.header("1. Load a Video")
    url = st.text_input("Enter your URL here: ")
    process_btn = st.button("Process video")

    if process_btn and url:
        vid_id = get_id(url)
        if vid_id == "Incorrect URL":
            st.error("Please enter a valid youtube URL")
        else:
            with st.spinner("Processing the video..."):
                vector_store=build_vector_store(vid_id)
            st.success("Video Processed, Ready to chat")

        st.session_state["vector_store"] = vector_store
        st.session_state["video_id"] = vid_id
        st.session_state["messages"] = []

if "vector_store" not in st.session_state:
    st.info("Paste a Youtube URL in the sidebar.")
else:
    st.caption(f"Currently chatting with video ID: `{st.session_state['video_id']}`")

    for msg in st.session_state.get("messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_query := st.chat_input("Ask anything about the video..."):
        st.session_state["messages"].append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                vid_id=get_id(url)
                response = get_results(user_query,vid_id)  
                st.markdown(response)

        st.session_state["messages"].append({"role": "assistant", "content": response})









              

