import logging
from pathlib import Path
from typing import Union

from submission_integrity.chunking import chunk_documents
from submission_integrity.embeddings import embed_documents, init_embeddings
from submission_integrity.loaders.discovery import orchestrate_loading
from submission_integrity.normalization import normalize_documents
from submission_integrity.search.indexer import add_vectors_to_index, init_index
from submission_integrity.checks.internal_similarity import internal_peer_similarity_check
from submission_integrity.checks.external_similarity import external_similarity_check
from submission_integrity.checks.ai_likelihood import ai_likelihood_check
from submission_integrity.reports import build_payload, write_reports


logger = logging.getLogger(__name__)
# have to perform three checks
# 1-> internal peer similarity by doing cosine similarity check betweenn the chunks
# 2-> external similarity checjk, still a cosine similarity check but between the chunks of the input and the chunks of the reference collecftion
# 3 ->  passing to an AI judge or using heuristics

def pipeline(
    input_path: Union[str, Path],
    top_k: int = 5,
    similarity_threshold: float = 0.80,
    output_dir: Union[str, Path] = "output",
):

    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"The path '{input_path}' does not exist.")

    logger.info("Loading input documents from '%s'.", input_path)
    skipped_files = []
    documents = orchestrate_loading(input_path, skipped_files)
    logger.info("Loaded %d document pages or video segments.", len(documents))

    logger.info("Normalizing text and checking for shared prompts.")
    documents = normalize_documents(documents)
    logger.info("Splitting document text into chunks.")
    chunks = chunk_documents(documents) if documents else []
    logger.info("Created %d chunks.", len(chunks))

    if not chunks:
        logger.warning("No chunks were created; writing an empty report set.")
        payload = {"documents": [], "skipped_files": skipped_files}
        write_reports(payload, output_dir)
        return payload

    logger.info("Initializing the embedding model.")
    embeddings = init_embeddings()
    logger.info("Embedding %d candidate chunks.", len(chunks))
    document_vectors = embed_documents(embeddings, chunks)

    logger.info("Building the peer search index.")
    index, chunk_map = init_index()
    add_vectors_to_index(index, chunk_map, chunks, document_vectors)

    logger.info("Checking internal peer similarity.")
    peer_results = internal_peer_similarity_check(
        chunks,
        index,
        document_vectors,
        chunk_map,
        top_k,
        similarity_threshold,
    )

    logger.info("Checking external reference similarity.")
    external_results = external_similarity_check(
        chunks,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
    )

    logger.info("Checking AI-generated text likelihood.")
    ai_scores = ai_likelihood_check(chunks)

    logger.info("Building per-document reports.")
    payload = build_payload(documents, peer_results, external_results, ai_scores)
    payload["skipped_files"] = skipped_files
    logger.info("Writing JSON and Markdown reports to '%s'.", output_dir)
    write_reports(payload, output_dir)
    logger.info("Pipeline complete.")
    return payload
    
