from langchain_text_splitters import RecursiveCharacterTextSplitter



def get_splitted_text(transcript):
    splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 150)
    splitted_text = splitter.split_text(transcript)
    return splitted_text