# Submission Integrity Checker

Review a batch of PDF, DOCX, and MP4 submissions for overlap with peers and local reference text. The CLI writes a score matrix and per-document reports with the passages behind each finding.

## Run the sample corpus

Use Python 3.13, the version used for the evaluation. From the repository root, create the environment and install the pinned runtime dependencies in one command.

```bash
python3.13 -m venv .venv && .venv/bin/python -m pip install -e .
```

```bash
./integrity-check --input_dir ./sample_submissions --output_dir ./output --verbose
```

The first run downloads the embedding, transcription, and AI detection models from Hugging Face. Later runs can use `HF_HUB_OFFLINE=1` once those models are cached. To use the installed command, activate the virtual environment and run `integrity-check` with the same arguments. The input can also be a single file. Use a fresh output directory when comparing runs so older reports are easy to distinguish.

- `output/summary.csv` lists each file, its scores or skip reason, and its risk label.
- Each processed file gets a JSON report and a Markdown report under `output/<document_id>/`.
- The [dataset manifest](sample_submissions/dataset_manifest.json) lists the intended matches, authorship labels, and skipped files. [EVALUATION.md](EVALUATION.md) gives the observed results.

## Pipeline architecture

```mermaid
flowchart TD
    CLI["integrity-check CLI"] --> Inputs["Discover PDF, DOCX, and MP4 submissions"]
    Inputs --> Load["Extract text or transcribe audio"]
    Load --> Normalize["Normalize text and remove shared prompts"]
    Normalize --> Chunks["Split into chunks with page or timestamp metadata"]
    Load -.-> Skipped["Record unreadable or empty files"]

    Chunks --> Embed["Embed submission chunks with MiniLM"]
    Embed --> PeerIndex["Build submission FAISS index"]
    PeerIndex --> Peer["Find peer matches and exclude the same document"]

    References["Bundled reference texts"] --> RefIndex["Chunk and embed references in a separate FAISS index"]
    RefIndex --> External["Compare submission chunks with references"]
    Chunks --> External

    Chunks --> AI["Score AI likelihood with RoBERTa"]
    Peer --> Payload["Build document scores, risk labels, and match evidence"]
    External --> Payload
    AI --> Payload

    Payload --> Reports["Write one JSON and one Markdown report per document"]
    Payload --> Summary["Write batch summary CSV"]
    Skipped --> Summary
```

## Project layout

```text
src/submission_integrity/
  cli.py            Command-line arguments and logging
  pipeline.py       Runs the processing steps in order
  loaders/          File discovery and PDF, DOCX, and MP4 extraction
  normalization.py  Text cleanup and shared prompt handling
  chunking.py       Text splitting
  embeddings.py     Embedding model and vector generation
  checks/           Peer, external reference, and AI checks
  search/           FAISS indexing, vector search, and reference ingestion
  reports.py        Scores and report output
  data/reference/   Text bundled for the external reference check
sample_submissions/ Labeled assignment corpus and manifest
input/              Extra demo inputs
tests/              External matching sanity check
```

To call the pipeline from Python, import `pipeline` from `submission_integrity.pipeline`.

## Models used

| Stage | Model | How the pipeline uses it |
| --- | --- | --- |
| Text embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Produces 384-dimensional vectors for peer and reference matching. Its tokenizer also measures chunk length. |
| AI text classification | `fakespot-ai/roberta-base-ai-text-detection-v1` | Estimates AI authorship for each text chunk using a RoBERTa classifier. The report combines those scores into a document score. |
| Speech recognition | Whisper Small via `Systran/faster-whisper-small` | Transcribes MP4 audio into timestamped text segments. It runs on CPU with INT8 quantization. |
| Speech activity detection | Silero VAD v6, bundled with faster-whisper | Filters out sections without speech before transcription. |

## How scoring works

1. Extract text with PyPDF and python-docx. Transcribe MP4 audio with faster-whisper Small on CPU and keep the time range of each transcript segment. Log unreadable and empty inputs and continue processing the batch.
2. Clean whitespace and strip repeated short PDF headers or footers. Exclude a repeated opening paragraph if it has at least 30 words and appears before at least five distinct bodies. Keep page and timestamp metadata through the 220-token chunks with 32-token overlap.
3. Embed text with all-MiniLM-L6-v2 and search an in-memory FAISS flat inner product index. Normalizing vectors makes their inner product cosine similarity. Exclude matches from the same document and keep up to five matches per query chunk at cosine similarity 0.80 or above by default. The external check uses the same method against the bundled reference corpus.
4. Calculate peer and external scores as the percentage of document chunks with at least one qualifying match. Average the RoBERTa AI detector's chunk scores weighted by text length. The reports include match scores, both passages, and available page or timestamp citations.

## Assumptions

- Any peer or external coverage of at least 50% yields high risk. Coverage of at least 20% or AI likelihood of at least 80% yields medium risk. Other processed submissions are low risk.
- The AI score is a review signal with no measured false positive rate on human text in this corpus. Similar passages can reflect common source material or legitimate quotation. Review the cited evidence before making an integrity decision.
- The local reference collection stands in for external search. The shared prompt rule targets identical openings across a cohort. Paraphrased templates, repeating body text, and prompts without a paragraph boundary can require reviewer judgment.
- PDF page numbers and video segment timestamps are available. DOCX extraction has no reliable rendered page numbers and the reports use passages to locate matches in Word. Image-only PDFs require OCR beyond this prototype.

## Scaling to 10,000 submissions

```mermaid
flowchart TD
    Upload["Submissions arrive"] --> Storage["Store original files in object storage"]
    Storage --> Intake["Enqueue one extraction job per file"]
    Intake --> DocsQueue["Document parsing queue"]
    Intake --> VideoQueue["Video transcription queue"]
    DocsQueue --> Docs["CPU workers extract PDF and DOCX text"]
    VideoQueue --> Video["Transcription workers use GPUs as demand grows"]
    Docs --> Chunks["Normalize text and store chunks with citation metadata"]
    Video --> Chunks

    Chunks --> Embed["Batch embedding jobs and store normalized vectors"]
    Embed --> Index["Publish the cohort HNSW index after ingestion"]
    Index --> Jobs["Enqueue scoring jobs"]
    Jobs --> Match["Retrieve candidates, exclude self-matches, and rerank with exact cosine similarity"]
    Reference["Separate reference index"] --> Match
    Jobs --> AI["Batch AI likelihood scoring"]
    Chunks -.-> AI
    Match --> Reports["Write per-document reports and a batch summary"]
    AI --> Reports
```

Store original files in object storage and enqueue one extraction job per file. Use separate queues for CPU document parsing and resource-intensive video transcription. Keep transcription models loaded per worker, batch model inference, and use GPU workers for video or inference when queue delay and measured throughput justify the cost. Bound concurrency by memory and transcript duration. Use input hashes and model versions as job keys so retries can reuse completed extraction and embeddings.

At 20 chunks per submission, 10,000 submissions produce about 200,000 vectors. Their raw storage alone is about 293 MiB at 384 float32 values each, before metadata and index overhead. An exhaustive comparison across those chunks would involve about 40 billion ordered vector comparisons. Use an HNSW index partitioned by competition or cohort and keep the reference collection separate. Save normalized vectors and passage locations outside the search index. Retrieve a bounded candidate set, filter out the source document, and rerank candidates with exact cosine similarity. Compare approximate recall against flat FAISS on a labeled subset before choosing index parameters.

Publish a cohort index after the ingestion stage so each document sees the same peer corpus, then enqueue scoring and reporting. Track queue delay, transcription seconds per audio minute, embedding throughput, retrieval recall, and time to first report. Audio duration and model inference drive compute costs. Index and metadata size drive memory costs. Scale each worker pool using measured queue delay and cost per processed submission.

## AI assistance

I used Codex to help choose Python dependencies for the pipeline, plan the scoring mechanism, build the report payload, generate the JSON and Markdown reports, and create the synthetic input data. The dataset contains no private student submissions.
