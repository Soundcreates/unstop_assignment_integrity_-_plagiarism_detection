from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
from langchain_core.documents import Document

def load_pdf(file_path) -> list[Document]:
    path = Path(file_path)
    loader = PyPDFLoader(path)
    documents = loader.load()
    new_documents = []
    for doc in documents:
        content = doc.page_content.strip()
        if len(content) == 0:
            continue

        metadata = dict(doc.metadata)
        metadata.update(
            {
                "file_name": path.name,
                "file_type": path.suffix.lower(),
                "source": str(path),
            }
        )
        new_documents.append(Document(page_content=content, metadata=metadata))

    return new_documents



