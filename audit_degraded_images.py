
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.face_pipeline import (
    FaceNotDetectedError,
    FacePipelineError,
    MultipleFacesDetectedError,
    extract_embedding,
)


# ---------------------------------------------------------------------
# Project paths and fixed experiment settings
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

PAIR_CSV = (
    PROJECT_ROOT
    / "methodology_preparation"
    / "07_threshold_calibration"
    / "local_output"
    / "common_test_comparison_set"
    / "common_test_pairs.csv"
)

MANIFEST_CSV = (
    PROJECT_ROOT
    / "methodology_preparation"
    / "05_image_degradation"
    / "full_output"
    / "full_manifest.csv"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "methodology_preparation"
    / "07_threshold_calibration"
    / "local_output"
    / "degraded_test_audit"
)

PIPELINE_DIMENSIONS = {
    "A": 512,
    "B": 4096,
    "C": 512,
}

CONDITIONS = [
    "blur_mild",
    "blur_moderate",
    "blur_severe",
    "brightness_mild",
    "brightness_moderate",
    "brightness_severe",
    "combined_mild",
    "combined_moderate",
    "combined_severe",
    "jpeg_mild",
    "jpeg_moderate",
    "jpeg_severe",
    "noise_mild",
    "noise_moderate",
    "noise_severe",
    "resolution_mild",
    "resolution_moderate",
    "resolution_severe",
]

EXPECTED_TEST_PAIRS = 19248
EXPECTED_GENUINE_PAIRS = 1992
EXPECTED_IMPOSTOR_PAIRS = 17256
EXPECTED_UNIQUE_PROBES = 4631
EXPECTED_FULL_TEST_PROBES = 6274
EXPECTED_CONDITIONS = 18


# ---------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def normalise_relative_path(value: str) -> str:
    return str(value).replace("\\", "/").strip()


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")

    temporary_path.replace(path)


def resolve_manifest_image(relative_path: str) -> Path:
    relative = Path(relative_path.replace("/", "\\"))

    if relative.is_absolute():
        raise ValueError(f"Absolute image path is not permitted: {relative_path}")

    resolved = (PROJECT_ROOT / relative).resolve()

    if not resolved.is_relative_to(PROJECT_ROOT.resolve()):
        raise ValueError(f"Image path is outside the project: {relative_path}")

    if not resolved.is_file():
        raise FileNotFoundError(f"Degraded image not found: {resolved}")

    return resolved


# ---------------------------------------------------------------------
# Load and validate the common Test comparison set
# ---------------------------------------------------------------------

def load_common_test_probes() -> set[str]:
    if not PAIR_CSV.is_file():
        raise FileNotFoundError(f"Common Test pairs CSV not found: {PAIR_CSV}")

    pairs = pd.read_csv(PAIR_CSV)

    required_columns = {
        "Split",
        "ComparisonType",
        "ProbeImage",
        "ReferenceImage",
    }

    missing = required_columns - set(pairs.columns)

    if missing:
        raise ValueError(f"Pair CSV is missing columns: {sorted(missing)}")

    pairs = pairs[pairs["Split"] == "Test"].copy()

    if len(pairs) != EXPECTED_TEST_PAIRS:
        raise ValueError(
            f"Expected {EXPECTED_TEST_PAIRS} Test comparisons; "
            f"found {len(pairs)}."
        )

    genuine_count = int((pairs["ComparisonType"] == "Genuine").sum())
    impostor_count = int((pairs["ComparisonType"] == "Impostor").sum())

    if genuine_count != EXPECTED_GENUINE_PAIRS:
        raise ValueError(
            f"Expected {EXPECTED_GENUINE_PAIRS} genuine comparisons; "
            f"found {genuine_count}."
        )

    if impostor_count != EXPECTED_IMPOSTOR_PAIRS:
        raise ValueError(
            f"Expected {EXPECTED_IMPOSTOR_PAIRS} impostor comparisons; "
            f"found {impostor_count}."
        )

    probes = {
        normalise_relative_path(value)
        for value in pairs["ProbeImage"].dropna().astype(str)
    }

    if len(probes) != EXPECTED_UNIQUE_PROBES:
        raise ValueError(
            f"Expected {EXPECTED_UNIQUE_PROBES} unique Test probes; "
            f"found {len(probes)}."
        )

    print(f"Validated Test comparisons: {len(pairs):,}")
    print(f"Genuine comparisons: {genuine_count:,}")
    print(f"Impostor comparisons: {impostor_count:,}")
    print(f"Unique Test probes: {len(probes):,}")

    return probes


# ---------------------------------------------------------------------
# Load and validate the degradation manifest
# ---------------------------------------------------------------------


def load_degradation_manifest(
    expected_probes: set[str],
) -> dict[str, dict[str, str]]:
    if not MANIFEST_CSV.is_file():
        raise FileNotFoundError(
            f"Degradation manifest not found: {MANIFEST_CSV}"
        )

    manifest = pd.read_csv(MANIFEST_CSV)

    required_columns = {
        "Split",
        "ProbeImage",
        "Condition",
        "OutputPath",
        "Width",
        "Height",
    }

    missing = required_columns - set(manifest.columns)

    if missing:
        raise ValueError(
            f"Degradation manifest is missing columns: {sorted(missing)}"
        )

    manifest = manifest[manifest["Split"] == "Test"].copy()

    manifest["ProbeImage"] = manifest["ProbeImage"].map(
        normalise_relative_path
    )

    manifest["OutputPath"] = manifest["OutputPath"].astype(str)
    manifest["Condition"] = manifest["Condition"].astype(str)

    # First validate the complete Test degradation manifest.
    actual_conditions = set(manifest["Condition"].unique())

    if actual_conditions != set(CONDITIONS):
        raise ValueError(
            "The degradation manifest does not contain exactly the "
            "expected 18 conditions.\n"
            f"Missing: {sorted(set(CONDITIONS) - actual_conditions)}\n"
            f"Unexpected: {sorted(actual_conditions - set(CONDITIONS))}"
        )

    full_test_probe_set = set(manifest["ProbeImage"].unique())

    if len(full_test_probe_set) != EXPECTED_FULL_TEST_PROBES:
        raise ValueError(
            f"Expected {EXPECTED_FULL_TEST_PROBES} unique probes in the "
            f"full Test manifest; found {len(full_test_probe_set)}."
        )

    expected_full_records = (
        EXPECTED_FULL_TEST_PROBES * EXPECTED_CONDITIONS
    )

    if len(manifest) != expected_full_records:
        raise ValueError(
            f"Expected {expected_full_records:,} records in the full "
            f"Test manifest; found {len(manifest):,}."
        )

    # Confirm that every common Test probe exists in the full manifest.
    missing_probes = expected_probes - full_test_probe_set

    if missing_probes:
        raise ValueError(
            f"{len(missing_probes)} common Test probes are missing "
            "from the degradation manifest."
        )

    # Restrict the manifest to the 4,631 probes used in the
    # common Test comparison set.
    manifest = manifest[
        manifest["ProbeImage"].isin(expected_probes)
    ].copy()

    expected_common_records = (
        EXPECTED_UNIQUE_PROBES * EXPECTED_CONDITIONS
    )

    if len(manifest) != expected_common_records:
        raise ValueError(
            f"Expected {expected_common_records:,} records for the "
            f"common Test probes; found {len(manifest):,}."
        )

    result = {}

    for condition in CONDITIONS:
        condition_rows = manifest[
            manifest["Condition"] == condition
        ].copy()

        if len(condition_rows) != EXPECTED_UNIQUE_PROBES:
            raise ValueError(
                f"{condition}: expected {EXPECTED_UNIQUE_PROBES} records; "
                f"found {len(condition_rows)}."
            )

        if condition_rows["ProbeImage"].duplicated().any():
            raise ValueError(
                f"{condition}: duplicate ProbeImage records found."
            )

        condition_map = dict(
            zip(
                condition_rows["ProbeImage"],
                condition_rows["OutputPath"],
            )
        )

        if set(condition_map) != expected_probes:
            raise ValueError(
                f"{condition}: probe list does not match the common Test set."
            )

        result[condition] = condition_map

    print(
        f"Validated full Test manifest records: {len(full_test_probe_set) * EXPECTED_CONDITIONS:,}"
    )
    print(f"Full Test probes: {len(full_test_probe_set):,}")
    print(f"Common Test probes selected: {len(expected_probes):,}")
    print(f"Relevant manifest records: {len(manifest):,}")
    print(f"Conditions: {len(result)}")
    print("Each condition contains all 4,631 common Test probes.")

    return result



# ---------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------

def load_checkpoint(
    status_file: Path,
    embedding_file: Path,
    expected_images: set[str],
    expected_dimensions: int,
) -> tuple[dict[str, dict], int]:
    if not status_file.exists() and not embedding_file.exists():
        return {}, 0

    if not status_file.exists() or not embedding_file.exists():
        raise RuntimeError(
            "Only part of the checkpoint exists. Do not delete files "
            "automatically; inspect the condition output folder first."
        )

    records = {}
    expected_offset = 0

    with status_file.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            image_path = normalise_relative_path(record["image_path"])

            if image_path not in expected_images:
                raise ValueError(
                    f"Unexpected image in checkpoint at line {line_number}: "
                    f"{image_path}"
                )

            if image_path in records:
                raise ValueError(
                    f"Duplicate checkpoint image: {image_path}"
                )

            status = record.get("status")

            if status not in {
                "SUCCESS",
                "NO_FACE",
                "MULTIPLE_FACES",
                "EXTRACTION_ERROR",
            }:
                raise ValueError(
                    f"Invalid checkpoint status at line {line_number}: "
                    f"{status}"
                )

            if status == "SUCCESS":
                if record.get("embedding_dimensions") != expected_dimensions:
                    raise ValueError(
                        f"Unexpected embedding dimensions for {image_path}"
                    )

                if record.get("embedding_offset") != expected_offset:
                    raise ValueError(
                        f"Unexpected embedding offset for {image_path}"
                    )

                expected_offset += expected_dimensions * 4

            else:
                if record.get("embedding_offset") is not None:
                    raise ValueError(
                        f"Non-success record has an embedding offset: "
                        f"{image_path}"
                    )

            records[image_path] = record

    actual_size = embedding_file.stat().st_size

    if actual_size < expected_offset:
        raise ValueError(
            "Embedding file is smaller than the checkpoint records. "
            f"Expected at least {expected_offset} bytes; "
            f"found {actual_size} bytes."
        )

    if actual_size > expected_offset:
        print(
            f"Removing {actual_size - expected_offset} unrecorded "
            "trailing embedding bytes from the checkpoint."
        )

        with embedding_file.open("r+b") as file:
            file.truncate(expected_offset)

    return records, expected_offset


# ---------------------------------------------------------------------
# Run one condition
# ---------------------------------------------------------------------

def run_condition(
    pipeline_id: str,
    condition: str,
    condition_map: dict[str, str],
    expected_images: set[str],
    output_root: Path,
    max_images: int | None,
) -> dict:
    dimensions = PIPELINE_DIMENSIONS[pipeline_id]

    condition_output = (
        output_root
        / f"pipeline_{pipeline_id}"
        / condition
    )
    condition_output.mkdir(parents=True, exist_ok=True)

    status_file = condition_output / "status.jsonl"
    embedding_file = condition_output / "embeddings.f32"
    metadata_file = condition_output / "metadata.json"
    summary_file = condition_output / "summary.json"

    selected_images = sorted(expected_images)

    if max_images is not None:
        selected_images = selected_images[:max_images]

    selected_set = set(selected_images)

    metadata = {
        "pipeline_id": pipeline_id,
        "condition": condition,
        "split": "Test",
        "dataset": "Original LFW with simulated image degradation",
        "expected_embedding_dimensions": dimensions,
        "selected_probe_count": len(selected_images),
        "max_images": max_images,
        "pair_csv": PAIR_CSV.name,
        "pair_csv_sha256": sha256_file(PAIR_CSV),
        "manifest_csv": MANIFEST_CSV.name,
        "manifest_csv_sha256": sha256_file(MANIFEST_CSV),
        "condition_probe_count": len(condition_map),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    if metadata_file.exists():
        with metadata_file.open("r", encoding="utf-8") as file:
            existing_metadata = json.load(file)

        for key in (
            "pipeline_id",
            "condition",
            "split",
            "expected_embedding_dimensions",
            "selected_probe_count",
            "max_images",
            "pair_csv_sha256",
            "manifest_csv_sha256",
        ):
            if existing_metadata.get(key) != metadata.get(key):
                raise ValueError(
                    f"Existing metadata does not match this run: {key}. "
                    "Use a separate output directory for a different run."
                )
    else:
        if status_file.exists() or embedding_file.exists():
            raise RuntimeError(
                "Checkpoint data exists without metadata. "
                "Inspect the output folder before proceeding."
            )

        atomic_write_json(metadata_file, metadata)

    completed, embedding_offset = load_checkpoint(
        status_file,
        embedding_file,
        selected_set,
        dimensions,
    )

    pending_images = [
        image for image in selected_images
        if image not in completed
    ]

    print()
    print("=" * 68)
    print(f"Pipeline: {pipeline_id}")
    print(f"Condition: {condition}")
    print(f"Selected images: {len(selected_images):,}")
    print(f"Already completed: {len(completed):,}")
    print(f"Remaining: {len(pending_images):,}")
    print("=" * 68)

    success_count = sum(
        1 for record in completed.values()
        if record["status"] == "SUCCESS"
    )
    no_face_count = sum(
        1 for record in completed.values()
        if record["status"] == "NO_FACE"
    )
    multiple_count = sum(
        1 for record in completed.values()
        if record["status"] == "MULTIPLE_FACES"
    )
    error_count = sum(
        1 for record in completed.values()
        if record["status"] == "EXTRACTION_ERROR"
    )

    with status_file.open("a", encoding="utf-8") as status_out, \
            embedding_file.open("ab") as embedding_out:

        for index, image_path in enumerate(pending_images, start=1):
            output_path = condition_map[image_path]

            record = {
                "image_path": image_path,
                "status": None,
                "embedding_offset": None,
                "embedding_dimensions": None,
                "error": None,
            }

            try:
                image_file = resolve_manifest_image(output_path)

                result = extract_embedding(
                    image_file,
                    pipeline_id,
                )

                if not isinstance(result, dict) or "embedding" not in result:
                    raise TypeError(
                        "extract_embedding() did not return a dictionary "
                        "containing an 'embedding' field."
                    )

                vector = np.asarray(
                    result["embedding"],
                    dtype=np.float32,
                ).reshape(-1)

                if vector.size != dimensions:
                    raise ValueError(
                        f"Expected {dimensions} embedding values; "
                        f"received {vector.size}."
                    )

                if not np.isfinite(vector).all():
                    raise ValueError(
                        "Embedding contains NaN or infinite values."
                    )

                record["status"] = "SUCCESS"
                record["embedding_offset"] = embedding_offset
                record["embedding_dimensions"] = dimensions

                embedding_out.write(vector.tobytes())
                embedding_out.flush()

                embedding_offset += vector.nbytes
                success_count += 1

            except FaceNotDetectedError as error:
                record["status"] = "NO_FACE"
                record["error"] = str(error)[:1000]
                no_face_count += 1

            except MultipleFacesDetectedError as error:
                record["status"] = "MULTIPLE_FACES"
                record["error"] = str(error)[:1000]
                multiple_count += 1

            except Exception as error:
                record["status"] = "EXTRACTION_ERROR"
                record["error"] = (
                    f"{type(error).__name__}: {error}"
                )[:1000]
                error_count += 1

            status_out.write(json.dumps(record) + "\n")
            status_out.flush()

            completed[image_path] = record

            if index % 100 == 0 or index == len(pending_images):
                print(
                    f"Processed {index:,}/{len(pending_images):,} remaining | "
                    f"SUCCESS={success_count:,} | "
                    f"NO_FACE={no_face_count:,} | "
                    f"MULTIPLE_FACES={multiple_count:,} | "
                    f"ERROR={error_count:,}"
                )

    summary = {
        "pipeline_id": pipeline_id,
        "condition": condition,
        "split": "Test",
        "selected_unique_probes": len(selected_images),
        "completed_unique_probes": len(completed),
        "status_counts": {
            "SUCCESS": success_count,
            "NO_FACE": no_face_count,
            "MULTIPLE_FACES": multiple_count,
            "EXTRACTION_ERROR": error_count,
        },
        "embedding_dimensions": dimensions,
        "embedding_file_bytes": embedding_file.stat().st_size,
        "status_file": status_file.name,
        "embedding_file": embedding_file.name,
        "metadata_file": metadata_file.name,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }

    if len(completed) != len(selected_images):
        raise RuntimeError(
            "Audit did not complete all selected images. "
            "The checkpoint has been preserved."
        )

    atomic_write_json(summary_file, summary)

    print()
    print(f"Completed: Pipeline {pipeline_id} / {condition}")
    print(json.dumps(summary["status_counts"], indent=2))

    return summary


# ---------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audit degraded Test images for face extraction success "
            "using one selected verification pipeline."
        )
    )

    parser.add_argument(
        "--pipeline",
        required=True,
        choices=["A", "B", "C"],
        help="Pipeline to audit.",
    )

    parser.add_argument(
        "--condition",
        choices=CONDITIONS,
        help="Run one degradation condition. Omit to run all 18.",
    )

    parser.add_argument(
        "--max-images",
        type=int,
        help=(
            "Optional image limit for a smoke test. "
            "Use a separate output directory for smoke tests."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for audit files.",
    )

    args = parser.parse_args()

    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be at least 1.")

    if args.max_images is not None and args.condition is None:
        parser.error(
            "Use --condition when specifying --max-images."
        )

    output_root = args.output_dir.resolve()

    print("Loading and validating the common Test comparison set...")
    expected_probes = load_common_test_probes()

    print()
    print("Loading and validating the degradation manifest...")
    manifest = load_degradation_manifest(expected_probes)

    selected_conditions = (
        [args.condition]
        if args.condition
        else CONDITIONS
    )

    all_summaries = []

    for condition in selected_conditions:
        summary = run_condition(
            pipeline_id=args.pipeline,
            condition=condition,
            condition_map=manifest[condition],
            expected_images=expected_probes,
            output_root=output_root,
            max_images=args.max_images,
        )

        all_summaries.append(summary)

    run_summary = {
        "pipeline_id": args.pipeline,
        "split": "Test",
        "conditions_completed": len(all_summaries),
        "conditions": all_summaries,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }

    if args.max_images is None:
        summary_path = (
            output_root
            / f"pipeline_{args.pipeline}"
            / "pipeline_audit_summary.json"
        )
        atomic_write_json(summary_path, run_summary)

    print()
    print("AUDIT RUN FINISHED")
    print(f"Pipeline: {args.pipeline}")
    print(f"Conditions completed: {len(all_summaries)}")
    print(f"Output directory: {output_root}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print(
            "\nAudit interrupted. Completed records have been checkpointed.",
            file=sys.stderr,
        )
        raise SystemExit(130)
