
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.models.threshold_calibration import calibrate_pipeline


PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_PAIR_CSV = (
    PROJECT_ROOT
    / "methodology_preparation"
    / "07_threshold_calibration"
    / "local_output"
    / "common_comparison_set"
    / "common_development_pairs.csv"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "methodology_preparation"
    / "07_threshold_calibration"
    / "local_output"
)


def sha256_file(file_path: Path) -> str:
    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def save_json_safely(output_path: Path, data: dict) -> None:
    temporary_path = output_path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, allow_nan=False)
        file.write("\n")

    temporary_path.replace(output_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate one face-verification pipeline."
    )

    parser.add_argument(
        "--pipeline",
        required=True,
        choices=["A", "B", "C"],
        help="Pipeline identifier.",
    )

    parser.add_argument(
        "--dataset-root",
        required=True,
        type=Path,
        help="Path to the original LFW dataset root.",
    )

    parser.add_argument(
        "--pair-csv",
        type=Path,
        default=DEFAULT_PAIR_CSV,
        help="Comparison-pair CSV. Defaults to the common development comparison set.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Local directory for calibration results.",
    )

    args = parser.parse_args()

    pair_csv = args.pair_csv.resolve()
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()

    if not pair_csv.is_file():
        print(f"ERROR: Comparison CSV not found: {pair_csv}")
        return 1

    if not dataset_root.is_dir():
        print(f"ERROR: Dataset directory not found: {dataset_root}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / f"pipeline_{args.pipeline}_calibration.json"
    )

    if output_path.exists():
        print(f"ERROR: Result file already exists: {output_path}")
        print("Review the existing result before deciding whether to rerun.")
        return 1

    print("=" * 65)
    print("FACE VERIFICATION THRESHOLD CALIBRATION")
    print("=" * 65)
    print(f"Pipeline: {args.pipeline}")
    print(f"Comparison CSV: {pair_csv.name}")
    print(f"Dataset root: {dataset_root}")
    print("Calibration split: Development only")
    print("Image condition: Original, clean LFW images")
    print("")

    try:
        csv_checksum = sha256_file(pair_csv)

        print(f"Comparison CSV SHA-256: {csv_checksum}")
        print("Starting calibration. Please allow the process to finish.")
        print("")

        result = calibrate_pipeline(
            pair_csv=pair_csv,
            dataset_root=dataset_root,
            pipeline_id=args.pipeline,
        )

        output = {
            "calibration_timestamp_utc": (
                datetime.now(timezone.utc).isoformat()
            ),
            "comparison_csv": pair_csv.name,
            "comparison_csv_sha256": csv_checksum,
            "calibration_split": "Development",
            "image_condition": "Original clean LFW",
            "dataset_name": "Original LFW",
            "comparison_set_eligibility_rule": (
                "Both reference and probe images must have successful "
                "embedding extraction in all three pipelines (A, B and C)."
            ),
            "result": result,
        }

        save_json_safely(output_path, output)

        print("")
        print("=" * 65)
        print("CALIBRATION COMPLETED")
        print("=" * 65)
        print(json.dumps(result, indent=4))
        print("")
        print(f"Result saved to: {output_path}")

        return 0

    except Exception as exc:
        print("")
        print("=" * 65)
        print("CALIBRATION FAILED")
        print("=" * 65)
        print(f"{type(exc).__name__}: {exc}")
        print("No successful calibration result was saved.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
