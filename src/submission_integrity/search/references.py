
import logging
from functools import lru_cache
from pathlib import Path
from typing import Union

from langchain_core.documents import Document

from submission_integrity.chunking import chunk_documents
from submission_integrity.embeddings import embed_documents, init_embeddings
from submission_integrity.search.indexer import add_vectors_to_index, init_index


DEFAULT_REFERENCE_DIR = Path(__file__).resolve().parent.parent / "data" / "reference"
logger = logging.getLogger(__name__)


def _load_reference_documents(reference_dir: Path) -> list[Document]:
    if not reference_dir.exists():
        raise FileNotFoundError(f"Reference folder '{reference_dir}' does not exist.")
    if not reference_dir.is_dir():
        raise ValueError(f"Reference path '{reference_dir}' is not a directory.")

    text_files = sorted(
        (
            path
            for path in reference_dir.rglob("*")
            if path.is_file() and path.suffix.lower() == ".txt"
        ),
        key=lambda path: str(path).lower(),
    )

    documents = []
    for path in text_files:
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            continue

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "document_id": f"external:{path.relative_to(reference_dir).as_posix()}",
                    "file_name": path.name,
                    "file_type": path.suffix.lower(),
                    "source": str(path),
                    "source_type": "synthetic_local_reference",
                },
            )
        )

    return documents


@lru_cache(maxsize=1)
def _build_and_cache_reference_index(reference_dir: str):
    reference_path = Path(reference_dir)
    logger.info("Loading reference documents from '%s'.", reference_path)
    documents = _load_reference_documents(reference_path)
    if not documents:
        raise ValueError(f"No non-empty .txt references found in '{reference_path}'.")

    logger.info("Loaded %d reference documents; chunking them.", len(documents))
    chunks = chunk_documents(documents)
    if not chunks:
        raise ValueError(f"No chunks were produced from '{reference_path}'.")

    logger.info("Created %d reference chunks; initializing embeddings.", len(chunks))
    embeddings = init_embeddings()
    logger.info("Embedding reference chunks.")
    vectors = embed_documents(embeddings, chunks)

    logger.info("Adding reference vectors to the FAISS index.")
    index, chunk_map = init_index()
    add_vectors_to_index(index, chunk_map, chunks, vectors)
    logger.info("Reference index is ready.")

    return {
        "embeddings": embeddings,
        "index": index,
        "chunk_map": chunk_map,
        "reference_count": len(documents),
        "chunk_count": len(chunks),
    }


def get_reference_index(reference_dir: Union[str, Path] = DEFAULT_REFERENCE_DIR):
    resolved_path = str(Path(reference_dir).resolve())
    return _build_and_cache_reference_index(resolved_path)


def clear_reference_index_cache():
    _build_and_cache_reference_index.cache_clear()


def main():
    reference_data = get_reference_index()


if __name__ == "__main__":
    main()
