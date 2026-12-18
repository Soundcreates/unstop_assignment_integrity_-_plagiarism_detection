
import logging
from pathlib import Path
from typing import Union

from langchain_core.documents import Document

from submission_integrity.embeddings import embed_documents
from submission_integrity.search.references import DEFAULT_REFERENCE_DIR, get_reference_index
from submission_integrity.search.similarity import check_similarity


logger = logging.getLogger(__name__)

# here basically we will run the same similarty check with the extra chunking and embeddings steps just against a reference set and not internal peer matching

def external_similarity_check(
    candidate_chunks: list[Document],
    reference_dir: Union[str, Path] = DEFAULT_REFERENCE_DIR,
    top_k: int = 5,
    similarity_threshold: float = 0.80,
):
    if not candidate_chunks:
        return []

    logger.info("Preparing the local reference index from '%s'.", reference_dir)
    reference_data = get_reference_index(reference_dir)
    logger.info(
        "Reference index ready: %d documents and %d chunks.",
        reference_data["reference_count"],
        reference_data["chunk_count"],
    )
    embeddings = reference_data["embeddings"]
    reference_index = reference_data["index"]
    reference_chunk_map = reference_data["chunk_map"]

    logger.info("Embedding %d chunks for external matching.", len(candidate_chunks))
    candidate_vectors = embed_documents(embeddings, candidate_chunks)
    results = []

    for chunk_number, candidate_chunk in enumerate(candidate_chunks):
        if chunk_number == 0 or (chunk_number + 1) % 10 == 0 or chunk_number + 1 == len(candidate_chunks):
            logger.info(
                "External matching: chunk %d/%d.",
                chunk_number + 1,
                len(candidate_chunks),
            )
        if not candidate_chunk.metadata.get("document_id"):
            raise ValueError("Candidate chunks must have a document_id in metadata.")

        external_matches = check_similarity(
            index=reference_index,
            query_vector=candidate_vectors[chunk_number],
            query_chunk=candidate_chunk,
            chunk_map=reference_chunk_map,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

        results.append(
            {
                "query_document_id": candidate_chunk.metadata.get("document_id"),
                "query_passage": candidate_chunk.page_content,
                "query_metadata": candidate_chunk.metadata,
                "external_matches": external_matches,
            }
        )

    return results
