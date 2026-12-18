from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

def init_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},  
        encode_kwargs={"normalize_embeddings": True},  
    )
    return embeddings


# passing the embeddings in the parameters for optimization and to avoid re initializing the object mutliple times per request
def embed_documents(embeddings, documents: list[Document]):
    texts = [document.page_content for document in documents]
    return embeddings.embed_documents(texts)


def embed_query(embeddings, query):
    query_vector = embeddings.embed_query(query)

    return query_vector

