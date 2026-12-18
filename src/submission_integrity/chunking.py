from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer
from langchain_core.documents import Document

def chunk_documents(documents : list[Document]) -> list[Document]:
    tokenizer = AutoTokenizer.from_pretrained(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer,
        chunk_size=220,
        chunk_overlap=32,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(documents)
    chunks = [Document(page_content=chunk.page_content, metadata=chunk.metadata) for chunk in chunks]
    return chunks