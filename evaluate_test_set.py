
"""
Independent Test-set evaluation for the facial recognition dissertation.

Uses:
- Common Test comparison set
- Previously generated Test image extraction audits
- Stored float32 embeddings
- Fixed thresholds calibrated using Development data

This script does not:
- Extract new embeddings
- Perform face detection
- Recalibrate thresholds
- Modify existing calibration or audit results
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT))

from src.models.face_comparison import verify_embeddings


LOCAL_OUTPUT = (
    PROJECT_ROOT
    / "methodology_preparation"
    / "07_threshold_calibration"
    / "local_output"
)

DEFAULT_PAIR_CSV = (
    LOCAL_OUTPUT
    / "common_test_comparison_set"
    / "common_test_pairs.csv"
)

DEFAULT_AUDIT_DIR = LOCAL_OUTPUT / "test_image_audit"

DEFAULT_CALIBRATION_DIR = LOCAL_OUTPUT

DEFAULT_OUTPUT_DIR = LOCAL_OUTPUT / "test_evaluation"

PIPELINES = {
    "A": {
        "name": "MTCNN + Facenet512",
        "dimensions": 512,
        "expected_successful_images": 6086,
    },
    "B": {
        "name": "MTCNN + VGG-Face",
        "dimensions": 4096,
        "expected_successful_images": 6086,
    },
    "C": {
        "name": "YOLOv8n + Facenet512",
        "dimensions": 512,
        "expected_successful_images": 5640,
    },
}

EXPECTED_COMPARISONS = 19248
EXPECTED_GENUINE = 1992
EXPECTED_IMPOSTOR = 17256

EXPECTED_ELIGIBILITY_RULE = (
    "Both reference and probe images must have successful "
    "embedding extraction in all three pipelines (A, B and C)."
)

REQUIRED_PAIR_COLUMNS = [
    "PairID",
    "Split",
    "ComparisonType",
    "ReferenceIdentity",
    "ReferenceImage",
    "ProbeIdentity",
    "ProbeImage",
    "ExpectedOutcome",
]


def normalise_image_path(value):
    """Normalise image paths for consistent dictionary lookup."""
    return str(value).replace("/", "\\").strip()


def calculate_sha256(file_path):
    """Calculate the SHA-256 checksum of a file."""
    digest = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_pairs(pair_csv):
    """Load and validate the common Test comparison CSV."""

    pairs = []

    with open(
        pair_csv,
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        missing = [
            column
            for column in REQUIRED_PAIR_COLUMNS
            if column not in (reader.fieldnames or [])
        ]

        if missing:
            raise ValueError(
                f"Test comparison CSV is missing columns: {missing}"
            )

        seen_ids = set()

        for row in reader:

            if row["Split"] != "Test":
                raise ValueError(
                    f"Unexpected split in pair {row['PairID']}."
                )

            pair_id = row["PairID"]

            if not pair_id or pair_id in seen_ids:
                raise ValueError(
                    f"Missing or duplicate PairID: {pair_id}"
                )

            seen_ids.add(pair_id)

            if row["ComparisonType"] == "Genuine":
                expected_outcome = "Accept"

            elif row["ComparisonType"] == "Impostor":
                expected_outcome = "Reject"

            else:
                raise ValueError(
                    f"Invalid comparison type in {pair_id}."
                )

            if row["ExpectedOutcome"] != expected_outcome:
                raise ValueError(
                    f"Unexpected outcome in pair {pair_id}."
                )

            row["ReferenceImage"] = normalise_image_path(
                row["ReferenceImage"]
            )

            row["ProbeImage"] = normalise_image_path(
                row["ProbeImage"]
            )

            if not row["ReferenceImage"] or not row["ProbeImage"]:
                raise ValueError(
                    f"Missing image path in pair {pair_id}."
                )

            pairs.append(row)

    genuine = sum(
        row["ComparisonType"] == "Genuine"
        for row in pairs
    )

    impostor = sum(
        row["ComparisonType"] == "Impostor"
        for row in pairs
    )

    if len(pairs) != EXPECTED_COMPARISONS:
        raise ValueError(
            f"Expected {EXPECTED_COMPARISONS} comparisons, "
            f"found {len(pairs)}."
        )

    if genuine != EXPECTED_GENUINE:
        raise ValueError(
            f"Expected {EXPECTED_GENUINE} genuine comparisons, "
            f"found {genuine}."
        )

    if impostor != EXPECTED_IMPOSTOR:
        raise ValueError(
            f"Expected {EXPECTED_IMPOSTOR} impostor comparisons, "
            f"found {impostor}."
        )

    return pairs


def load_calibration(pipeline_id, calibration_dir):
    """Load a fixed threshold from Development calibration."""

    path = (
        calibration_dir
        / f"pipeline_{pipeline_id}_calibration.json"
    )

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if data.get("calibration_split") != "Development":
        raise ValueError(
            f"Pipeline {pipeline_id} calibration is not "
            "marked as Development."
        )

    result = data.get("result", {})

    if result.get("pipeline_id") != pipeline_id:
        raise ValueError(
            f"Pipeline ID mismatch in calibration file: {path}"
        )

    if result.get("distance_metric") != "cosine":
        raise ValueError(
            f"Unexpected distance metric for Pipeline {pipeline_id}."
        )

    if (
        data.get("comparison_set_eligibility_rule")
        != EXPECTED_ELIGIBILITY_RULE
    ):
        raise ValueError(
            f"Unexpected eligibility rule in {path}."
        )

    threshold = float(result["threshold"])

    if not math.isfinite(threshold) or not 0 <= threshold <= 2:
        raise ValueError(
            f"Invalid threshold for Pipeline {pipeline_id}."
        )

    return {
        "threshold": threshold,
        "calibration_timestamp_utc": data.get(
            "calibration_timestamp_utc"
        ),
        "calibration_csv": data.get("comparison_csv"),
        "calibration_csv_sha256": data.get(
            "comparison_csv_sha256"
        ),
        "calibration_split": data.get("calibration_split"),
    }


def load_pipeline_audit(pipeline_id, audit_dir):
    """Load an audit and its stored embeddings."""

    config = PIPELINES[pipeline_id]
    dimensions = config["dimensions"]

    metadata_path = (
        audit_dir
        / f"pipeline_{pipeline_id}_metadata.json"
    )

    status_path = (
        audit_dir
        / f"pipeline_{pipeline_id}_status.jsonl"
    )

    embedding_path = (
        audit_dir
        / f"pipeline_{pipeline_id}_embeddings.f32"
    )

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if metadata.get("split") != "Test":
        raise ValueError(
            f"Pipeline {pipeline_id} audit is not marked as Test."
        )

    if metadata.get("pipeline_id") != pipeline_id:
        raise ValueError(
            f"Pipeline ID mismatch in {metadata_path}."
        )

    if metadata.get("embedding_dimensions") != dimensions:
        raise ValueError(
            f"Unexpected embedding dimensions for Pipeline {pipeline_id}."
        )

    records = {}

    with open(status_path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            record = json.loads(line)

            image_path = normalise_image_path(
                record["image_path"]
            )

            if image_path in records:
                raise ValueError(
                    f"Duplicate image in Pipeline {pipeline_id} "
                    f"audit: {image_path}"
                )

            records[image_path] = record

    if len(records) != 7450:
        raise ValueError(
            f"Pipeline {pipeline_id}: expected 7,450 audit "
            f"records, found {len(records)}."
        )

    successful_records = [
        record
        for record in records.values()
        if record.get("status") == "SUCCESS"
    ]

    if len(successful_records) != config["expected_successful_images"]:
        raise ValueError(
            f"Pipeline {pipeline_id}: unexpected number of "
            "successful embeddings."
        )

    file_size = embedding_path.stat().st_size

    expected_size = (
        len(successful_records) * dimensions * 4
    )

    if file_size != expected_size:
        raise ValueError(
            f"Pipeline {pipeline_id}: embedding file size "
            f"mismatch. Expected {expected_size}, found {file_size}."
        )

    expected_offsets = set(
        range(
            0,
            expected_size,
            dimensions * 4,
        )
    )

    actual_offsets = set()

    for record in successful_records:

        offset = record.get("embedding_offset")
        record_dimensions = record.get("embedding_dimensions")

        if not isinstance(offset, int) or offset < 0:
            raise ValueError(
                f"Invalid embedding offset in Pipeline {pipeline_id}."
            )

        if offset % 4 != 0:
            raise ValueError(
                f"Unaligned embedding offset in Pipeline {pipeline_id}."
            )

        if record_dimensions != dimensions:
            raise ValueError(
                f"Unexpected dimensions in Pipeline {pipeline_id} audit."
            )

        if offset + dimensions * 4 > file_size:
            raise ValueError(
                f"Embedding offset exceeds file size in Pipeline {pipeline_id}."
            )

        actual_offsets.add(offset)

    if actual_offsets != expected_offsets:
        raise ValueError(
            f"Pipeline {pipeline_id}: embedding offsets are "
            "incomplete, duplicated or inconsistent."
        )

    embeddings = np.memmap(
        embedding_path,
        dtype=np.float32,
        mode="r",
    )

    print(
        f"Pipeline {pipeline_id}: loaded "
        f"{len(successful_records)} embeddings."
    )

    return records, embeddings


def get_embedding(image_path, records, embeddings, dimensions):
    """Retrieve an embedding using its byte offset."""

    record = records.get(normalise_image_path(image_path))

    if record is None:
        raise ValueError(
            f"Image missing from audit: {image_path}"
        )

    if record.get("status") != "SUCCESS":
        raise ValueError(
            f"Image does not have SUCCESS status: {image_path}"
        )

    offset_bytes = record["embedding_offset"]

    start = offset_bytes // 4
    end = start + dimensions

    vector = embeddings[start:end]

    if len(vector) != dimensions:
        raise ValueError(
            f"Incorrect embedding length for {image_path}."
        )

    if not np.isfinite(vector).all():
        raise ValueError(
            f"Non-finite embedding value found for {image_path}."
        )

    return vector.tolist()


def calculate_metrics(tp, fp, tn, fn):
    """Calculate binary classification metrics."""

    def divide(numerator, denominator):
        if denominator == 0:
            return None
        return numerator / denominator

    far = divide(fp, fp + tn)
    frr = divide(fn, fn + tp)

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)

    accuracy = divide(
        tp + tn,
        tp + fp + tn + fn,
    )

    f1 = divide(
        2 * tp,
        2 * tp + fp + fn,
    )

    if recall is not None and specificity is not None:
        balanced_accuracy = (recall + specificity) / 2
    else:
        balanced_accuracy = None

    return {
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "far": far,
        "frr": frr,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1,
        "balanced_accuracy": balanced_accuracy,
    }


def evaluate(pair_csv, audit_dir, calibration_dir, output_dir):
    """Run the independent Test evaluation."""

    output_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = output_dir / "test_evaluation_predictions.csv"
    summary_path = output_dir / "test_evaluation_summary.json"

    if predictions_path.exists() or summary_path.exists():
        raise FileExistsError(
            "Evaluation output already exists. "
            "Please preserve existing results and choose "
            "a new output directory if a rerun is required."
        )

    print("\nLoading common Test comparisons...")

    pairs = load_pairs(pair_csv)

    print(f"Loaded {len(pairs)} Test comparisons.")

    pair_sha256 = calculate_sha256(pair_csv)

    pipeline_data = {}
    pipeline_results = {}

    for pipeline_id, config in PIPELINES.items():

        print(f"\nPreparing Pipeline {pipeline_id}...")

        calibration = load_calibration(
            pipeline_id,
            calibration_dir,
        )

        records, embeddings = load_pipeline_audit(
            pipeline_id,
            audit_dir,
        )

        pipeline_data[pipeline_id] = {
            "records": records,
            "embeddings": embeddings,
            "dimensions": config["dimensions"],
            "threshold": calibration["threshold"],
        }

        pipeline_results[pipeline_id] = {
            "pipeline_name": config["name"],
            "threshold": calibration["threshold"],
            "threshold_source": calibration,
            "genuine_comparisons": 0,
            "impostor_comparisons": 0,
            "true_positive": 0,
            "false_positive": 0,
            "true_negative": 0,
            "false_negative": 0,
        }

    prediction_rows = []

    print("\nStarting Test evaluation...")

    for index, pair in enumerate(pairs, start=1):

        prediction = {
            "PairID": pair["PairID"],
            "Split": pair["Split"],
            "ComparisonType": pair["ComparisonType"],
            "ReferenceIdentity": pair["ReferenceIdentity"],
            "ReferenceImage": pair["ReferenceImage"],
            "ProbeIdentity": pair["ProbeIdentity"],
            "ProbeImage": pair["ProbeImage"],
            "ExpectedOutcome": pair["ExpectedOutcome"],
        }

        for pipeline_id, config in PIPELINES.items():

            data = pipeline_data[pipeline_id]

            reference_embedding = get_embedding(
                pair["ReferenceImage"],
                data["records"],
                data["embeddings"],
                data["dimensions"],
            )

            probe_embedding = get_embedding(
                pair["ProbeImage"],
                data["records"],
                data["embeddings"],
                data["dimensions"],
            )

            result = verify_embeddings(
                reference_embedding,
                probe_embedding,
                data["threshold"],
            )

            predicted_outcome = (
                "Accept" if result["is_match"] else "Reject"
            )

            correct = (
                predicted_outcome == pair["ExpectedOutcome"]
            )

            prefix = f"Pipeline_{pipeline_id}"

            prediction[f"{prefix}_Distance"] = result["distance"]
            prediction[f"{prefix}_Threshold"] = result["threshold"]
            prediction[f"{prefix}_PredictedOutcome"] = predicted_outcome
            prediction[f"{prefix}_Correct"] = correct

            metrics = pipeline_results[pipeline_id]

            if pair["ComparisonType"] == "Genuine":

                metrics["genuine_comparisons"] += 1

                if result["is_match"]:
                    metrics["true_positive"] += 1
                else:
                    metrics["false_negative"] += 1

            else:

                metrics["impostor_comparisons"] += 1

                if result["is_match"]:
                    metrics["false_positive"] += 1
                else:
                    metrics["true_negative"] += 1

        prediction_rows.append(prediction)

        if index % 1000 == 0:
            print(
                f"Processed {index:,} / {len(pairs):,} comparisons."
            )

    print(f"Processed all {len(pairs):,} comparisons.")

    for pipeline_id, metrics in pipeline_results.items():

        calculated = calculate_metrics(
            metrics["true_positive"],
            metrics["false_positive"],
            metrics["true_negative"],
            metrics["false_negative"],
        )

        metrics.update(calculated)

        print(
            f"\nPipeline {pipeline_id}: "
            f"FAR={metrics['far']:.4%}, "
            f"FRR={metrics['frr']:.4%}, "
            f"Accuracy={metrics['accuracy']:.4%}"
        )

    timestamp = datetime.now(timezone.utc).isoformat()

    summary = {
        "evaluation_timestamp_utc": timestamp,
        "evaluation_split": "Test",
        "dataset": "Original LFW",
        "image_condition": "Original clean LFW",
        "comparison_csv": pair_csv.name,
        "comparison_csv_sha256": pair_sha256,
        "total_comparisons": len(pairs),
        "genuine_comparisons": EXPECTED_GENUINE,
        "impostor_comparisons": EXPECTED_IMPOSTOR,
        "positive_class": "Genuine comparison accepted",
        "classification_rule": (
            "A pair is classified as a match when cosine "
            "distance is less than or equal to its fixed "
            "Development threshold."
        ),
        "threshold_policy": (
            "All thresholds were calibrated using Development "
            "data and remained unchanged during Test evaluation."
        ),
        "eligibility_rule": EXPECTED_ELIGIBILITY_RULE,
        "metrics": pipeline_results,
        "statistical_note": (
            "Comparison pairs may share identities and images. "
            "The pair-level metrics should not be interpreted "
            "as if all comparisons were statistically independent."
        ),
    }

    print("\nSaving evaluation results...")

    csv_fields = list(prediction_rows[0].keys())

    temporary_csv = predictions_path.with_suffix(".csv.tmp")

    with open(
        temporary_csv,
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=csv_fields,
        )

        writer.writeheader()
        writer.writerows(prediction_rows)

    temporary_csv.replace(predictions_path)

    temporary_json = summary_path.with_suffix(".json.tmp")

    with open(
        temporary_json,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

        file.write("\n")

    temporary_json.replace(summary_path)

    print("\nTEST EVALUATION COMPLETED")
    print("=========================")
    print(f"Comparisons: {len(pairs):,}")

    for pipeline_id, metrics in pipeline_results.items():

        print(f"\nPipeline {pipeline_id}: {metrics['pipeline_name']}")
        print(f"Threshold: {metrics['threshold']:.10f}")
        print(f"FAR: {metrics['far']:.4%}")
        print(f"FRR: {metrics['frr']:.4%}")
        print(f"Accuracy: {metrics['accuracy']:.4%}")
        print(f"Balanced accuracy: {metrics['balanced_accuracy']:.4%}")
        print(f"F1 score: {metrics['f1_score']:.4%}")

    print("\nOutput files:")
    print(predictions_path)
    print(summary_path)


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate the three face-verification pipelines "
                    "on the independent Test comparison set."
    )

    parser.add_argument(
        "--pair-csv",
        type=Path,
        default=DEFAULT_PAIR_CSV,
    )

    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=DEFAULT_AUDIT_DIR,
    )

    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=DEFAULT_CALIBRATION_DIR,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    args = parser.parse_args()

    evaluate(
        pair_csv=args.pair_csv,
        audit_dir=args.audit_dir,
        calibration_dir=args.calibration_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
