from youtube_transcript_api import YouTubeTranscriptApi
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api._errors import NoTranscriptFound
from dotenv import load_dotenv

load_dotenv()
fetcher = YouTubeTranscriptApi()
chat_model = ChatGoogleGenerativeAI(model = 'gemini-3.5-flash-lite')
parser = StrOutputParser()

prompt = PromptTemplate.from_template(
    "Translate the following transcript excerpt accurately into natural English. "
    "Output ONLY the translated text without commentary:\n\n{chunk}"
)

chain = prompt | chat_model | parser



def get_transcript(vid_id):

    transcript_list =fetcher.list(vid_id)
    try:
        selected_transcript = transcript_list.find_transcript(language_codes=['en','en-US','en-GB']).fetch()
        return " ".join(snippet.text for snippet in selected_transcript)
    except NoTranscriptFound:
        selected_transcript = next(iter(transcript_list),None)
        if selected_transcript is None:
            return "No transcript available for this video."

        fetched_transcript = selected_transcript.fetch()
        full_transcript = " ".join(snippet.text for snippet in fetched_transcript)
        splitter = RecursiveCharacterTextSplitter(chunk_size = 4000, chunk_overlap = 0)
        splitted_text = splitter.split_text(full_transcript)
        transcript_chunks = chain.batch([{"chunk":c} for c in splitted_text])
        full_transcript = " ".join(transcript_chunks)
        return full_transcript


