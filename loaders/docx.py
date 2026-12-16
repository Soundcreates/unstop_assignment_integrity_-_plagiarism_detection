from pathlib import Path

from docx import Document as WordDocument
from langchain_core.documents import Document


def load_docx(file_path) -> list[Document]:
    path = Path(file_path)
    word_document = WordDocument(str(path))

    text_parts = []
    for paragraph in word_document.paragraphs:
        text = paragraph.text.strip()
        if text:
            text_parts.append(text)

    for table in word_document.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip() for cell in row.cells if cell.text.strip()
            )
            if row_text:
                text_parts.append(row_text)

    content = "\n\n".join(text_parts)
    if not content:
        return []

    return [
        Document(
            page_content=content,
            metadata={
                "file_name": path.name,
                "file_type": path.suffix.lower(),
                "source": str(path),
            },
        )
    ]
