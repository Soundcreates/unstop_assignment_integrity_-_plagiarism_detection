import argparse
import logging


def main():
    parser = argparse.ArgumentParser(
        prog="integrity-check",
        description="Check submissions for similarity and AI-generated text."
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Path to one input file or a folder of submissions.",
    )
    parser.add_argument(
        "--output_dir",
        default="output",
        help="Folder where each document's JSON and Markdown reports are saved.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Maximum number of matches to include per chunk.",
    )
    parser.add_argument(
        "--similarity_threshold",
        type=float,
        default=0.80,
        help="Minimum cosine similarity required for a match.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show progress messages while the pipeline runs.",
    )
    args = parser.parse_args()

    log_level = logging.INFO if args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    logging.info("Loading the pipeline and machine learning libraries.")
    from submission_integrity.pipeline import pipeline

    payload = pipeline(
        input_path=args.input_dir,
        top_k=args.top_k,
        similarity_threshold=args.similarity_threshold,
        output_dir=args.output_dir,
    )
    print(
        f"Wrote reports for {len(payload.get('documents', []))} documents "
        f"to '{args.output_dir}'."
    )
    if payload["skipped_files"]:
        print(f"Skipped {len(payload['skipped_files'])} files. See summary.csv for reasons.")


if __name__ == "__main__":
    main()
