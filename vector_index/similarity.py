
import faiss
import numpy as np

# this is the first type of check we are doing
def check_similarity(index,query_vector,query_chunk,chunk_map,top_k=5,similarity_threshold=0.80,):

    if index.ntotal == 0 or not chunk_map:
        return []
    if top_k <= 0:
        return []

    query_document_id = query_chunk.metadata.get("document_id")
    if not query_document_id:
        raise ValueError("Query chunks must have a document_id in metadata.")

    query_matrix = np.asarray(query_vector, dtype=np.float32).reshape(1, -1) #basically im transforming the query vector into the shape that faiss accepts
    if query_matrix.shape[1] != index.d:
        raise ValueError(
            f"Expected query dimension {index.d}, got {query_matrix.shape[1]}."
        )
    query_matrix = np.ascontiguousarray(query_matrix)
    faiss.normalize_L2(query_matrix)

    scores, ids = index.search(query_matrix, index.ntotal)
    results = []

    for score, vector_id in zip(scores[0], ids[0]):
        if vector_id == -1:
            continue

        matched_chunk = chunk_map.get(int(vector_id))
        if matched_chunk is None:
            continue

        matched_metadata = matched_chunk.metadata # since chunk are document object right so each chunk has metadata
        if matched_metadata.get("document_id") == query_document_id:
            continue

        similarity_score = float(score)
        if similarity_score < similarity_threshold:
            continue

        results.append(
            {
                "matched_document_id": matched_metadata.get("document_id"),
                "matched_file": matched_metadata.get("file_name"),
                "matched_passage": matched_chunk.page_content,
                "matched_metadata": matched_metadata,
                "similarity_score": similarity_score,
            }
        )

        if len(results) == top_k:
            break


    return results
