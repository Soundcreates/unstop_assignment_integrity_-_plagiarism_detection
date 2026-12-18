
import logging

from langchain_core.documents import Document
from transformers import pipeline as hf_pipeline


AI_MODEL_NAME = "fakespot-ai/roberta-base-ai-text-detection-v1"
logger = logging.getLogger(__name__)


def ai_likelihood_check(chunks: list[Document]):
    if not chunks:
        return {}

    chunks = [chunk for chunk in chunks if chunk.page_content.strip()] #basicaly filtering out the empty chunks
    if not chunks:
        return {}

    logger.info("Loading AI likelihood model '%s'.", AI_MODEL_NAME)
    classifier = hf_pipeline(
        "text-classification",
        model=AI_MODEL_NAME,
        device=-1,
    )
    texts = [chunk.page_content for chunk in chunks]
    logger.info("Scoring AI likelihood for %d chunks.", len(texts))
    predictions = classifier(texts, truncation=True, batch_size=8)

    scores_by_document = {}

    for chunk, prediction in zip(chunks, predictions):
        document_id = chunk.metadata.get("document_id")
        if not document_id:
            raise ValueError("Chunks must have a document_id in metadata.")

        label = prediction["label"].lower()
        score = float(prediction["score"])

        if label == "ai":
            ai_score = score
        elif label == "human":
            ai_score = 1 - score
        else:
            raise ValueError(f"Unexpected AI detector label: {prediction['label']}")

        text_length = len(chunk.page_content)
        if document_id not in scores_by_document:
            scores_by_document[document_id] = [0.0, 0]

        scores_by_document[document_id][0] += ai_score * text_length
        scores_by_document[document_id][1] += text_length

    document_scores = {}
    for document_id, score_data in scores_by_document.items():
        weighted_score = score_data[0] / score_data[1]
        document_scores[document_id] = round(weighted_score * 100, 2)

    logger.info("Finished AI likelihood scoring for %d documents.", len(document_scores))
    return document_scores
