import faiss
import numpy as np

def init_index():
    return faiss.IndexFlatIP(384), {}


def add_vectors_to_index(index, chunk_map, chunks, vectors):
    vectors = np.array(vectors, dtype=np.float32, copy=True)
    if vectors.ndim != 2:
        raise ValueError("Embedding vectors must be a 2D array.")
    if vectors.shape[1] != index.d:
        raise ValueError(
            f"Expected embedding dimension {index.d}, got {vectors.shape[1]}."
        )
    if len(chunks) != len(vectors):
        raise ValueError("The number of chunks must match the number of vectors.")
    if len(vectors) == 0:
        return

    faiss.normalize_L2(vectors)

    start_id = index.ntotal
    index.add(vectors)

    for i, chunk in enumerate(chunks):
        # FAISS stores the vector; this map preserves the matching source chunk.
        chunk_map[start_id + i] = chunk #the idx can be used as a key to retrieve the chunk of that specific vector_id 
