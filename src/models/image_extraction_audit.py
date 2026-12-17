
"""
Image-level extraction audit for the dissertation.

Processes each unique image in the selected dataset split once per pipeline.
Records extraction outcomes and saves successful embeddings locally.

Supports resuming interrupted audits.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.face_pipeline import (
    extract_embedding,
    get_pipeline_config,
    FaceNotDetectedError,
    MultipleFacesDetectedError,
    FacePipelineError,
)
from src.models.threshold_calibration import (
    load_comparison_pairs,
    resolve_image_path,
)


DEFAULT_PAIR_CSV = (
    Path("methodology_preparation")
    / "03_dataset_split"
    / "12_all_comparison_pairs.csv"
)

DEFAULT_OUTPUT_DIR = (
    Path("methodology_preparation")
    / "07_threshold_calibration"
    / "local_output"
    / "image_audit"
)


def sha256_file(file_path: Path) -> str:
    """Calculate a file's SHA-256 checksum."""

    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def get_unique_images(
    pairs: list[dict[str, str]],
) -> list[str]:
    """Return sorted unique reference and probe image paths."""

    image_paths = set()

    for pair in pairs:
        image_paths.add(pair["ReferenceImage"])
        image_paths.add(pair["ProbeImage"])

    return sorted(image_paths)


def load_checkpoint(
    status_file: Path,
    embeddings_file: Path,
    expected_images: set[str],
    expected_dimensions: int,
) -> dict[str, dict]:
    """
    Load completed image records.

    A partially written final JSONL line is discarded.
    Any unreferenced trailing embedding bytes are truncated.
    """

    records = {}
    expected_offset = 0
    valid_file_end = 0

    if status_file.exists():
        with status_file.open("rb+") as file:
            while True:
                line_start = file.tell()
                line = file.readline()

                if not line:
                    break

                try:
                    record = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    # Only an incomplete final line may be discarded.
                    if file.read(1):
                        raise ValueError(
                            "Invalid checkpoint line found before "
                            "the end of the status file."
                        )

                    file.seek(line_start)
                    file.truncate()
                    break

                if not line.endswith(b"\n"):
                    raise ValueError(
                        "Checkpoint contains a valid JSON record "
                        "without a terminating newline."
                    )

                image_path = record.get("image_path")
                status = record.get("status")

                if image_path not in expected_images:
                    raise ValueError(
                        f"Checkpoint contains an unexpected image: "
                        f"{image_path}"
                    )

                if image_path in records:
                    raise ValueError(
                        f"Duplicate checkpoint record: {image_path}"
                    )

                if status not in {
                    "SUCCESS",
                    "NO_FACE",
                    "MULTIPLE_FACES",
                    "EXTRACTION_ERROR",
                }:
                    raise ValueError(
                        f"Invalid checkpoint status for {image_path}"
                    )

                if status == "SUCCESS":
                    offset = record.get("embedding_offset")
                    dimensions = record.get("embedding_dimensions")

                    if offset != expected_offset:
                        raise ValueError(
                            "Embedding offsets are inconsistent "
                            "with the checkpoint."
                        )

                    if dimensions != expected_dimensions:
                        raise ValueError(
                            f"Unexpected embedding dimensions for "
                            f"{image_path}: {dimensions}"
                        )

                    expected_offset += dimensions * 4

                records[image_path] = record
                valid_file_end = file.tell()

    if embeddings_file.exists():
        actual_size = embeddings_file.stat().st_size

        if actual_size < expected_offset:
            raise ValueError(
                "Embedding file is shorter than the checkpoint "
                "requires. Do not resume this audit until investigated."
            )

        if actual_size > expected_offset:
            with embeddings_file.open("rb+") as file:
                file.truncate(expected_offset)

    elif expected_offset > 0:
        raise FileNotFoundError(
            "Checkpoint refers to embeddings, but the embeddings "
            "file is missing."
        )

    return records


def run_image_extraction_audit(
    pair_csv: str | Path,
    dataset_root: str | Path,
    pipeline_id: str,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    max_images: int | None = None,
    split: str = "Development",
) -> dict:
    """Run or resume an image-level extraction audit."""

    if split not in {"Development", "Test"}:
        raise ValueError(
            "Split must be either 'Development' or 'Test'."
        )

    pair_csv = Path(pair_csv).resolve()
    dataset_root = Path(dataset_root).resolve()
    output_dir = Path(output_dir).resolve()

    if not pair_csv.is_file():
        raise FileNotFoundError(
            f"Comparison CSV does not exist: {pair_csv}"
        )

    if not dataset_root.is_dir():
        raise NotADirectoryError(
            f"Dataset directory does not exist: {dataset_root}"
        )

    pipeline_id = pipeline_id.strip().upper()
    config = get_pipeline_config(pipeline_id)

    if max_images is not None and max_images <= 0:
        raise ValueError("--max-images must be greater than zero.")

    output_dir.mkdir(parents=True, exist_ok=True)

    status_file = output_dir / (
        f"pipeline_{pipeline_id}_status.jsonl"
    )

    embeddings_file = output_dir / (
        f"pipeline_{pipeline_id}_embeddings.f32"
    )

    metadata_file = output_dir / (
        f"pipeline_{pipeline_id}_metadata.json"
    )

    pairs = load_comparison_pairs(pair_csv, split)
    unique_images = get_unique_images(pairs)

    if max_images is not None:
        unique_images = unique_images[:max_images]

    expected_images = set(unique_images)
    expected_dimensions = config["expected_embedding_dimensions"]
    pair_csv_hash = sha256_file(pair_csv)

    metadata = {
        "split": split,
        "pipeline_id": pipeline_id,
        "pipeline_name": config["name"],
        "detector_backend": config["detector_backend"],
        "model_name": config["model_name"],
        "embedding_dimensions": expected_dimensions,
        "pair_csv": str(pair_csv),
        "pair_csv_sha256": pair_csv_hash,
        "dataset_root": str(dataset_root),
        "max_images": max_images,
    }

    if metadata_file.exists():
        existing_metadata = json.loads(
            metadata_file.read_text(encoding="utf-8")
        )

        if existing_metadata != metadata:
            raise ValueError(
                "Existing audit metadata does not match this run. "
                "Use a separate output directory or investigate "
                "the existing audit before continuing."
            )
    else:
        metadata_file.write_text(
            json.dumps(metadata, indent=4),
            encoding="utf-8",
        )

    records = load_checkpoint(
        status_file=status_file,
        embeddings_file=embeddings_file,
        expected_images=expected_images,
        expected_dimensions=expected_dimensions,
    )

    completed = set(records)
    remaining = [
        image_path
        for image_path in unique_images
        if image_path not in completed
    ]

    print("=" * 65)
    print(f"IMAGE EXTRACTION AUDIT — PIPELINE {pipeline_id}")
    print("=" * 65)
    print(f"Pipeline: {config['name']}")
    print(f"{split} comparisons: {len(pairs)}")
    print(f"Unique images in this run: {len(unique_images)}")
    print(f"Previously completed: {len(completed)}")
    print(f"Remaining: {len(remaining)}")
    print(f"Embedding dimensions: {expected_dimensions}")
    print()

    embedding_offset = sum(
        record["embedding_dimensions"] * 4
        for record in records.values()
        if record["status"] == "SUCCESS"
    )

    status_counts = {
        "SUCCESS": 0,
        "NO_FACE": 0,
        "MULTIPLE_FACES": 0,
        "EXTRACTION_ERROR": 0,
    }

    for record in records.values():
        status_counts[record["status"]] += 1

    with status_file.open("a", encoding="utf-8") as status_handle:
        with embeddings_file.open("ab") as embedding_handle:

            for index, relative_path in enumerate(remaining, start=1):

                try:
                    image_path = resolve_image_path(
                        dataset_root,
                        relative_path,
                    )

                    result = extract_embedding(
                        image_path=image_path,
                        pipeline_id=pipeline_id,
                    )

                    embedding = np.asarray(
                        result["embedding"],
                        dtype=np.float32,
                    )

                    if (
                        embedding.ndim != 1
                        or embedding.size != expected_dimensions
                        or not np.isfinite(embedding).all()
                    ):
                        raise FacePipelineError(
                            "Returned embedding failed audit validation."
                        )

                    embedding.tofile(embedding_handle)
                    embedding_handle.flush()
                    os.fsync(embedding_handle.fileno())

                    record = {
                        "image_path": relative_path,
                        "status": "SUCCESS",
                        "embedding_offset": embedding_offset,
                        "embedding_dimensions": expected_dimensions,
                        "error": None,
                    }

                    embedding_offset += expected_dimensions * 4

                except FaceNotDetectedError as exc:
                    record = {
                        "image_path": relative_path,
                        "status": "NO_FACE",
                        "embedding_offset": None,
                        "embedding_dimensions": None,
                        "error": str(exc),
                    }

                except MultipleFacesDetectedError as exc:
                    record = {
                        "image_path": relative_path,
                        "status": "MULTIPLE_FACES",
                        "embedding_offset": None,
                        "embedding_dimensions": None,
                        "error": str(exc),
                    }

                except Exception as exc:
                    record = {
                        "image_path": relative_path,
                        "status": "EXTRACTION_ERROR",
                        "embedding_offset": None,
                        "embedding_dimensions": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }

                status_handle.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
                status_handle.flush()
                os.fsync(status_handle.fileno())

                status_counts[record["status"]] += 1

                if index % 10 == 0 or index == len(remaining):
                    print(
                        f"Processed {index}/{len(remaining)} "
                        f"remaining images | "
                        f"Success: {status_counts['SUCCESS']} | "
                        f"No face: {status_counts['NO_FACE']} | "
                        f"Multiple: {status_counts['MULTIPLE_FACES']} | "
                        f"Errors: {status_counts['EXTRACTION_ERROR']}"
                    )

    summary = {
        "split": split,
        "pipeline_id": pipeline_id,
        "pipeline_name": config["name"],
        "images_in_this_run": len(unique_images),
        "completed_images": len(unique_images),
        "status_counts": status_counts,
        "status_file": str(status_file),
        "embeddings_file": str(embeddings_file),
    }

    summary_file = output_dir / (
        f"pipeline_{pipeline_id}_summary.json"
    )

    summary_file.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print()
    print("AUDIT COMPLETE")
    print(json.dumps(summary, indent=4))

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run or resume the image extraction audit."
    )

    parser.add_argument(
        "--pipeline",
        required=True,
        choices=["A", "B", "C"],
    )

    parser.add_argument(
    "--split",
    choices=["Development", "Test"],
    default="Development",
    help="Dataset split to audit.",
    )

    parser.add_argument(
        "--dataset-root",
        required=True,
    )

    parser.add_argument(
        "--pair-csv",
        default=str(DEFAULT_PAIR_CSV),
    )

    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional limit for a small test run.",
    )

    args = parser.parse_args()

    run_image_extraction_audit(
        pair_csv=args.pair_csv,
        dataset_root=args.dataset_root,
        pipeline_id=args.pipeline,
        split=args.split,
        output_dir=args.output_dir,
        max_images=args.max_images,
    )


if __name__ == "__main__":
    main()
