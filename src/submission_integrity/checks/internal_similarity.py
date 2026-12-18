import logging

from submission_integrity.search.similarity import check_similarity 


logger = logging.getLogger(__name__)

def internal_peer_similarity_check(
    chunks,
    index,
    document_vectors,
    chunk_map,
    top_k,
    similarity_threshold,
):
    results = []
    for chunk_number, query_chunk in enumerate(chunks):
        if chunk_number == 0 or (chunk_number + 1) % 10 == 0 or chunk_number + 1 == len(chunks):
            logger.info(
                "Internal matching: chunk %d/%d.", chunk_number + 1, len(chunks)
            )
        peer_matches = check_similarity(
            index=index,
            query_vector=document_vectors[chunk_number],
            query_chunk=query_chunk,
            chunk_map=chunk_map,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

        results.append(
            {
                "query_document_id": query_chunk.metadata.get("document_id"),
                "query_passage": query_chunk.page_content,
                "query_metadata": query_chunk.metadata,
                "peer_matches": peer_matches,
            }
        )

    return results
