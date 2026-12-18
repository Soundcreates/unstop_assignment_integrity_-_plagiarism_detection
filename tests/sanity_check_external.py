
from langchain_core.documents import Document

from submission_integrity.chunking import chunk_documents
from submission_integrity.checks.external_similarity import DEFAULT_REFERENCE_DIR, external_similarity_check


def main():
    reference_path = DEFAULT_REFERENCE_DIR / "ref_01_silk_road.txt"
    sample_text = reference_path.read_text(encoding="utf-8").strip()

    candidate_document = Document(
        page_content=sample_text,
        metadata={
            "document_id": "sanity_submission_001",
            "file_name": "sanity_submission_001.txt",
            "file_type": ".txt",
            "source": "sanity_submission_001.txt",
        },
    )
    candidate_chunks = chunk_documents([candidate_document])

    results = external_similarity_check(
        candidate_chunks,
        reference_dir=DEFAULT_REFERENCE_DIR,
        top_k=3,
        similarity_threshold=0.80,
    )

    matches = [
        match
        for result in results
        for match in result["external_matches"]
    ]
    if not matches:
        raise SystemExit("Sanity check failed: expected a match to the Silk Road reference.")

    best_match = max(matches, key=lambda match: match["similarity_score"])
    print("Sanity check passed.")
    print(f"Matched reference: {best_match['matched_file']}")
    print(f"Cosine similarity: {best_match['similarity_score']:.3f}")


if __name__ == "__main__":
    main()
