from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from pathlib import Path

load_dotenv()


parser = StrOutputParser()

embedding_model = GoogleGenerativeAIEmbeddings(model = "gemini-embedding-001")
chat_model = ChatGoogleGenerativeAI(model = 'gemini-3.5-flash-lite')
DB_Path = str(Path(__file__).resolve().parent/"chroma_db")

def get_results(query,vid_id):
    vector_store= Chroma(
    collection_name = f"vid_{vid_id}_db",
    embedding_function = embedding_model,
    persist_directory =DB_Path
    )
    def get_retriever(query: str):
        broad_keywords = ["summary", "summarize", "main topic", "main topics", "overview", "topics"]
        

        if any(word in query.lower() for word in broad_keywords):
            return vector_store.as_retriever(
                search_type="mmr",
                search_kwargs={"k": 50, "fetch_k": 50, "lambda_mult": 0.6}
            )
        else:
            # Specific retriever: fetches top 5 focused chunks for targeted Q&A
            return vector_store.as_retriever(
                search_type="mmr",
                search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.5}
            )


    def format_docs(context):
        context_text = "\n\n".join(chunk.page_content for chunk in context)
        return context_text

    parallel_chain = RunnableParallel(
        {'context_text' : RunnableLambda(get_retriever) | RunnableLambda(format_docs),
        "query" : RunnablePassthrough()}
    )

    prompt = PromptTemplate(
        template="You are a helpful assistant. Answer the following question in 3 lines or more using the context provided. If asked for summary or a query related to summary , summarize the documents based on the context available to you. Say I dont know only if the context is empty or the context is unrelated.And You don't have to add Based on the provided context in the response. \n context :{context_text}  \n question :{query}",
        input_variables=['context_text','query']
    )

    chain = parallel_chain|prompt | chat_model | parser

    results = chain.invoke(query)
    return results
