import os
import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supadata import Supadata  #
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    YouTubeTranscriptApiException,
)

load_dotenv()

fetcher = YouTubeTranscriptApi()
chat_model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
parser = StrOutputParser()

prompt = PromptTemplate.from_template(
    "Translate the following transcript excerpt accurately into natural English. "
    "Output ONLY the translated text without commentary:\n\n{chunk}"
)
chain = prompt | chat_model | parser


def translate_to_english(full_transcript: str) -> str:
    splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=0)
    splitted_text = splitter.split_text(full_transcript)
    transcript_chunks = chain.batch([{"chunk": c} for c in splitted_text])
    return " ".join(transcript_chunks)


def fetch_from_supadata(vid_id: str) -> str:
    api_key = st.secrets.get("SUPADATA_API_KEY") or os.getenv("SUPADATA_API_KEY")
    if not api_key:
        raise ValueError("SUPADATA_API_KEY is missing from Streamlit Secrets and .env")

    supadata = Supadata(api_key=api_key)  #
    transcript = supadata.transcript(
        url=f"https://www.youtube.com/watch?v={vid_id}",
        text=True,  
        mode="native",  
    )

    full_transcript = getattr(transcript, "content", "")
    lang = getattr(transcript, "lang", "en")

    if not full_transcript:
        return "No transcript available for this video."

    if not lang.startswith("en"):
        return translate_to_english(full_transcript)

    return full_transcript


def get_transcript(vid_id: str) -> str:
    try:
        transcript_list = fetcher.list(vid_id)
        try:
            selected_transcript = transcript_list.find_transcript(
                language_codes=["en", "en-US", "en-GB"]
            ).fetch()
            return " ".join(snippet.text for snippet in selected_transcript)
        except NoTranscriptFound:
            selected_transcript = next(iter(transcript_list), None)
            if selected_transcript is None:
                return "No transcript available for this video."

            fetched_transcript = selected_transcript.fetch()
            full_transcript = " ".join(snippet.text for snippet in fetched_transcript)
            return translate_to_english(full_transcript)

    except YouTubeTranscriptApiException:
        return fetch_from_supadata(vid_id)
