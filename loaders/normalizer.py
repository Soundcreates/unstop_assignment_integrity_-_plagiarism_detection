import logging
import re
from collections import defaultdict


logger = logging.getLogger(__name__)


def _paragraphs(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return [part.strip() for part in re.split(r"\n[ \t]*\n", text) if part.strip()]


def _normalized(text):
    return " ".join(text.split()).casefold()


def normalize_documents(documents):
    pdf_pages = defaultdict(list)
    candidates = defaultdict(dict)

    for document in documents:
        metadata = document.metadata
        document_id = metadata["document_id"]
        file_type = metadata["file_type"]
        if file_type == ".pdf":
            pdf_pages[document_id].append(document)
        if file_type not in {".pdf", ".docx"} or metadata.get("page", 0) != 0:
            continue

        paragraphs = _paragraphs(document.page_content)
        if len(paragraphs) < 2 or len(paragraphs[0].split()) < 30:
            continue
        prefix = _normalized(paragraphs[0])
        body = _normalized(" ".join(paragraphs[1:]))
        candidates[prefix][document_id] = (document, paragraphs, body)

    for group in candidates.values():
        distinct_bodies = {body for _, _, body in group.values()}
        if len(distinct_bodies) >= 5:
            for document, paragraphs, _ in group.values():
                document.page_content = "\n\n".join(paragraphs[1:])
                logger.info("Removed shared opening prompt from '%s'.", document.metadata["document_id"])

    for pages in pdf_pages.values():
        if len(pages) < 2:
            continue
        lines_by_page = [page.page_content.strip().splitlines() for page in pages]
        if any(len(lines) < 3 for lines in lines_by_page):
            continue
        first_lines = {_normalized(lines[0]) for lines in lines_by_page}
        last_lines = {_normalized(lines[-1]) for lines in lines_by_page}
        remove_first = len(first_lines) == 1 and 0 < len(next(iter(first_lines)).split()) <= 12
        remove_last = len(last_lines) == 1 and 0 < len(next(iter(last_lines)).split()) <= 12
        for page, lines in zip(pages, lines_by_page):
            start = 1 if remove_first else 0
            end = len(lines) - 1 if remove_last else len(lines)
            page.page_content = "\n".join(lines[start:end])

    for document in documents:
        paragraphs = _paragraphs(document.page_content)
        document.page_content = "\n\n".join(" ".join(part.split()) for part in paragraphs)

    return [document for document in documents if document.page_content]
