import logging
from functools import lru_cache

import av
from faster_whisper import WhisperModel
from langchain_core.documents import Document
from pathlib import Path


logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _speech_model():
    return WhisperModel("small", device="cpu", compute_type="int8")


def load_mp4_local(file_path: str) -> list[Document]:
    true_path = Path(file_path)
    with av.open(str(true_path)) as video:
        if not video.streams.audio:
            raise ValueError("Video contains no audio track.")

    logger.info("Loading the speech recognition model for '%s'.", true_path.name)
    model = _speech_model()
    logger.info("Transcribing audio from '%s'.", true_path.name)
    #using faster-whisper as it has inbuilt mp4 reading functionality  via ffmpeg
    segments, _ = model.transcribe(str(true_path), beam_size=5, vad_filter=True)

    documents = []
    for segment in segments:
        content = segment.text.strip()
        if content:
            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "file_name": true_path.name,
                        "file_type": true_path.suffix.lower(),
                        "source": str(true_path),
                        "timestamp_start": segment.start,
                        "timestamp_end": segment.end,
                    },
                )
            )

    logger.info("Transcribed %d segments from '%s'.", len(documents), true_path.name)
    return documents
