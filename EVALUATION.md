# Evaluation

The CLI processed 13 of the 15 labeled submissions and skipped both invalid inputs. At a cosine threshold of 0.80 and a limit of five matches per chunk, it recovered 9 of 11 intended peer pairs and all 10 intended local reference pairs.

## Reproduce the run

Install the project using the [README](README.md), then run from the repository root.

```bash
./integrity-check --input_dir ./sample_submissions --output_dir ./output-evaluation --verbose
```

The recorded run used Python 3.13 on macOS and cached models. Use the [ground truth manifest](sample_submissions/dataset_manifest.json) with the JSON reports and `summary.csv` to compare observed results. Two files with no usable input are scored separately as ingestion cases.

## Measured results

A peer pair is positive if either submission reports the other. An external pair is positive if a submission reports the specified reference file. Each distinct pair counts once, even when multiple chunks match. The peer universe contains all 78 unordered pairs among 13 processed submissions. The external universe contains 156 possible pairs across the 13 submissions and 12 sources. Precision is TP divided by TP plus FP. Recall is TP divided by TP plus FN.

| Check | True positive | False positive | False negative | True negative | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Peer overlap | 9 | 0 | 2 | 67 | 100% | 81.8% |
| Local reference overlap | 10 | 0 | 0 | 146 | 100% | 100% |
| AI likelihood at 80% | 11 | — | 2 | — | — | 84.6% |

All 13 scored samples have LLM-written text or narration scripts. The AI results measure recall on this positive-only sample. Precision and the false positive rate require a separately labeled human-written set.

| Scenario | Observed result |
| --- | --- |
| Exact cross-format copy | Silk Road PDF 01 and DOCX 06 matched at cosine 1.0. |
| PDF and video overlap | Silk Road PDF page 1 matched MP4 11 at cosine 0.8437, with its transcript citation from 00:00:00 to 00:00:05. |
| DOCX paraphrase | DOCX 06 and DOCX 16 matched after rewording. Black Death PDF 04 and DOCX 09 also matched. |
| Common instructions | Verbose logs recorded removal of the shared opening from all five affected DOCX files. The independent Inca roads document had zero peer and external coverage. |
| Invalid input | The zero-byte PDF and no-audio MP4 had skip reasons in the CSV. The valid DOCX sorted after both was processed. |
| Batch output | 13 JSON files, 13 Markdown files, and one CSV with 15 data rows. |

## Misses and trade-offs

1. The Silk Road video missed both the related PDF 02 paraphrase and the DOCX 16 paraphrase. The exact-copy counterparts matched in the same run. A short Whisper segment can express less of the shared argument than a full text passage. Try indexing overlapping windows of adjacent transcript segments with combined timestamp ranges, then remeasure precision and recall on a held-out set.
2. The AI detector gave the scripted Silk Road and Wetlands narrations 45.76% and 73.84%, both below the 80% threshold. The run feeds individual transcript segments to a text classifier, so it has limited context for each prediction. Compare pooled transcript windows with individual segments and include human-written and human-spoken samples before calibrating a threshold.

MiniLM's 384-dimensional embeddings and FAISS flat search keep the CPU prototype compact and give exact cosine retrieval over its embeddings. The full scan grows with the total number of chunks. An approximate index can improve throughput at larger scale, with recall measured against the flat baseline. The present corpus is small and deliberately constructed, so these figures describe the fixtures and do not establish accuracy on real submissions.
