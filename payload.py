import csv
import json
from pathlib import Path


def _match_percentage(results, document_id, match_key):
    document_chunks = [
        result
        for result in results
        if result.get("query_document_id") == document_id
    ]
    if not document_chunks:
        return 0.0

    matched_chunks = sum(1 for result in document_chunks if result.get(match_key))
    return round(matched_chunks / len(document_chunks) * 100, 2)


def _get_location(query_metadata, matched_metadata):
    location = {}

    if query_metadata.get("page") is not None:
        location["query_page"] = query_metadata["page"] + 1
    if matched_metadata.get("page") is not None:
        location["matched_page"] = matched_metadata["page"] + 1

    query_start = query_metadata.get("timestamp_start")
    query_end = query_metadata.get("timestamp_end")
    if query_start is not None and query_end is not None:
        location["query_timestamp"] = (
            f"{_format_timestamp(query_start)} - {_format_timestamp(query_end)}"
        )

    matched_start = matched_metadata.get("timestamp_start")
    matched_end = matched_metadata.get("timestamp_end")
    if matched_start is not None and matched_end is not None:
        location["matched_timestamp"] = (
            f"{_format_timestamp(matched_start)} - {_format_timestamp(matched_end)}"
        )

    return location


def _format_timestamp(seconds):
    seconds = int(float(seconds))
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    remaining_seconds = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{remaining_seconds:02d}"


def _format_matches(results, document_id, match_key, multimodal_only=False):
    formatted_matches = []

    for result in results:
        if result.get("query_document_id") != document_id:
            continue

        query_metadata = result.get("query_metadata", {})
        query_file_type = (query_metadata.get("file_type") or "").lower()

        for match in result.get(match_key, []):
            matched_metadata = match.get("matched_metadata", {})
            matched_file_type = (matched_metadata.get("file_type") or "").lower()
            has_video = query_file_type == ".mp4" or matched_file_type == ".mp4"
            is_cross_format = query_file_type != matched_file_type

            if multimodal_only and not (has_video and is_cross_format):
                continue

            formatted_matches.append(
                {
                    "matched_document_id": match.get("matched_document_id"),
                    "matched_file": match.get("matched_file"),
                    "matched_source": matched_metadata.get("source"),
                    "similarity_score": round(
                        float(match.get("similarity_score", 0.0)), 4
                    ),
                    "query_passage": result.get("query_passage", ""),
                    "matched_passage": match.get("matched_passage", ""),
                    "location": _get_location(query_metadata, matched_metadata),
                }
            )

    return formatted_matches


def _get_risk_level(peer_score, external_score, ai_score):
    if peer_score >= 50 or external_score >= 50:
        return "HIGH"
    if peer_score >= 20 or external_score >= 20 or ai_score >= 80:
        return "MEDIUM"
    return "LOW"


def _get_explanation(peer_score, external_score, ai_score):
    reasons = []

    if peer_score > 0:
        reasons.append(f"{peer_score:.1f}% of chunks matched another submission.")
    if external_score > 0:
        reasons.append(f"{external_score:.1f}% of chunks matched a reference source.")
    if ai_score >= 80:
        reasons.append(f"AI detector likelihood was {ai_score:.1f}%.")
    if not reasons:
        return "No peer or external matches passed the configured threshold."

    return " ".join(reasons)


def build_payload(documents, peer_results, external_results, ai_scores):
    documents_by_id = {}
    for document in documents:
        metadata = document.metadata
        document_id = metadata.get("document_id")
        if document_id and document_id not in documents_by_id:
            documents_by_id[document_id] = metadata

    reports = []
    for document_id, metadata in documents_by_id.items():
        peer_score = _match_percentage(peer_results, document_id, "peer_matches")
        external_score = _match_percentage(
            external_results, document_id, "external_matches"
        )
        ai_score = round(float(ai_scores.get(document_id, 0.0)), 2)

        reports.append(
            {
                "document_id": document_id,
                "file_name": metadata.get("file_name"),
                "total_integrity_risk": _get_risk_level(
                    peer_score, external_score, ai_score
                ),
                "scores": {
                    "peer_similarity_percentage": peer_score,
                    "external_similarity_percentage": external_score,
                    "ai_generated_probability": ai_score,
                },
                "peer_matches": _format_matches(
                    peer_results, document_id, "peer_matches"
                ),
                "external_matches": _format_matches(
                    external_results, document_id, "external_matches"
                ),
                "multimodal_matches": _format_matches(
                    peer_results, document_id, "peer_matches", multimodal_only=True
                ),
                "explanations": _get_explanation(
                    peer_score, external_score, ai_score
                ),
            }
        )

    return {"documents": reports}


def _format_passage(passage):
    if not passage:
        return "> No passage available."

    return "\n".join(f"> {line}" for line in str(passage).splitlines())


def _format_match(match, number):
    lines = [
        f"### Match {number}: {match.get('matched_file') or 'Unknown file'}",
        f"- Similarity score: {match.get('similarity_score', 0.0)}",
    ]

    location = match.get("location", {})
    if location:
        lines.append("- Location: " + ", ".join(
            f"{key.replace('_', ' ').title()}: {value}"
            for key, value in location.items()
        ))

    if match.get("matched_source"):
        lines.append(f"- Source: {match['matched_source']}")

    lines.extend(
        [
            "",
            "**Query passage**",
            _format_passage(match.get("query_passage")),
            "",
            "**Matched passage**",
            _format_passage(match.get("matched_passage")),
        ]
    )
    return "\n".join(lines)


def build_markdown_report(report):
    scores = report.get("scores", {})
    lines = [
        f"# Integrity Report: {report.get('file_name') or report.get('document_id')}",
        "",
        f"- Document ID: {report.get('document_id', 'Unknown')}",
        f"- Overall risk: **{report.get('total_integrity_risk', 'Unknown')}**",
        "",
        "## Scores",
        "",
        "| Check | Score |",
        "| --- | ---: |",
        f"| Peer similarity | {scores.get('peer_similarity_percentage', 0.0)}% |",
        f"| External similarity | {scores.get('external_similarity_percentage', 0.0)}% |",
        f"| AI generated likelihood | {scores.get('ai_generated_probability', 0.0)}% |",
        "",
        "## Explanation",
        "",
        report.get("explanations") or "No explanation provided.",
    ]

    sections = [
        ("Peer matches", report.get("peer_matches", [])),
        ("External matches", report.get("external_matches", [])),
        ("Cross-modal matches", report.get("multimodal_matches", [])),
    ]

    for title, matches in sections:
        lines.extend(["", f"## {title}", ""])
        if not matches:
            lines.append("No matches passed the configured threshold.")
            continue

        for number, match in enumerate(matches, start=1):
            lines.append(_format_match(match, number))
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_reports(payload, output_dir="output"):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    report_files = []

    for report in payload.get("documents", []):
        document_id = report.get("document_id") or "document"
        safe_document_id = str(document_id).replace("/", "__").replace("\\", "__")
        document_output_path = output_path / safe_document_id
        document_output_path.mkdir(parents=True, exist_ok=True)

        json_path = document_output_path / f"json_{safe_document_id}.json"
        markdown_path = document_output_path / f"md_{safe_document_id}.md"

        json_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        markdown_path.write_text(
            build_markdown_report(report),
            encoding="utf-8",
        )
        report_files.extend([json_path, markdown_path])

    summary_path = output_path / "summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as summary_file:
        writer = csv.writer(summary_file)
        writer.writerow([
            "document_id", "status", "risk", "peer_similarity_percentage",
            "external_similarity_percentage", "ai_generated_probability", "reason",
        ])
        for report in payload.get("documents", []):
            scores = report["scores"]
            writer.writerow([
                report["document_id"], "processed", report["total_integrity_risk"],
                scores["peer_similarity_percentage"], scores["external_similarity_percentage"],
                scores["ai_generated_probability"], "",
            ])
        for skipped in payload.get("skipped_files", []):
            writer.writerow([skipped["document_id"], "skipped", "", "", "", "", skipped["reason"]])

    report_files.append(summary_path)
    return report_files
