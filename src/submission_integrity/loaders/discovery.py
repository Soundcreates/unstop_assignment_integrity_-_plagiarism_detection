import logging
from pathlib import Path
from typing import Union


SUPPORTED_SUFFIXES = {".pdf", ".docx", ".mp4"}
logger = logging.getLogger(__name__)


def _load_file(file_path: Path): #used when filepath is a single file
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        from submission_integrity.loaders.pdf import load_pdf

        return load_pdf(file_path)
    if suffix == ".docx":
        from submission_integrity.loaders.docx import load_docx

        return load_docx(file_path)
    if suffix == ".mp4":
        from submission_integrity.loaders.mp4 import load_mp4_local

        return load_mp4_local(str(file_path))

    raise ValueError(f"Unsupported file format: {file_path.suffix}")

def _get_all_supported_files(input_path: Path) -> list[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"The path '{input_path}' does not exist.")

    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
            raise ValueError(
                f"Unsupported file format '{input_path.suffix}'. "
                f"Supported formats are: {supported}."
            )
        return [input_path]

    if not input_path.is_dir():
        raise ValueError(f"The path '{input_path}' is not a file or directory.")

    all_files = []

    for path in input_path.rglob("*"):
        if path.is_file():
            if path.suffix.lower() in SUPPORTED_SUFFIXES:
                all_files.append(path)
            else:
                logger.warning("Skipping unsupported file format: %s", path)

    all_files.sort(key=lambda path: str(path).lower())
    return all_files



def orchestrate_loading(file_path: Union[str, Path], skipped_files=None):
    input_path = Path(file_path)
    files = _get_all_supported_files(input_path)
    documents = []
    logger.info("Found %d supported input files.", len(files))

    for file_number, path in enumerate(files, start=1):
        logger.info("Loading file %d/%d: '%s'.", file_number, len(files), path)
        if input_path.is_dir():
            document_id = path.relative_to(input_path).as_posix()
        else:
            document_id = path.name

        try:
            loaded_documents = _load_file(path)
        except ImportError:
            raise
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"
        else:
            reason = None if loaded_documents else "No extractable text or speech."

        if reason:
            logger.warning("Skipping '%s': %s", path, reason)
            if skipped_files is not None:
                skipped_files.append({"document_id": document_id, "reason": reason})
            continue

        for document in loaded_documents:#do keep in mind that these documents have a page_content as well
            document.metadata.update(
                {
                    "document_id": document_id,
                    "file_name": path.name,
                    "file_type": path.suffix.lower(),
                    "source": str(path),
                }
            )
            documents.append(document)
        logger.info("Loaded %d page or transcript segments from '%s'.", len(loaded_documents), path.name)

    return documents
