"""Evaluate degraded Test probes against unchanged clean reference embeddings.

Uses the common Test comparison set, clean Test reference embeddings,
per-condition degraded probe audits, and fixed Development thresholds.
It does not perform face detection, extract embeddings, or recalibrate thresholds.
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
    PROJECT_ROOT / "methodology_preparation" / "07_threshold_calibration" / "local_output"
)
DEFAULT_PAIR_CSV = LOCAL_OUTPUT / "common_test_comparison_set" / "common_test_pairs.csv"
DEFAULT_CLEAN_AUDIT_DIR = LOCAL_OUTPUT / "test_image_audit"
DEFAULT_DEGRADED_AUDIT_DIR = LOCAL_OUTPUT / "degraded_test_audit"
DEFAULT_CALIBRATION_DIR = LOCAL_OUTPUT
DEFAULT_OUTPUT_DIR = LOCAL_OUTPUT / "degraded_test_evaluation"

PIPELINES = {
    "A": {"name": "MTCNN + Facenet512", "dimensions": 512, "clean_success": 6086},
    "B": {"name": "MTCNN + VGG-Face", "dimensions": 4096, "clean_success": 6086},
    "C": {"name": "YOLOv8n + Facenet512", "dimensions": 512, "clean_success": 5640},
}

CONDITIONS = [
    "blur_mild", "blur_moderate", "blur_severe",
    "brightness_mild", "brightness_moderate", "brightness_severe",
    "combined_mild", "combined_moderate", "combined_severe",
    "jpeg_mild", "jpeg_moderate", "jpeg_severe",
    "noise_mild", "noise_moderate", "noise_severe",
    "resolution_mild", "resolution_moderate", "resolution_severe",
]

EXPECTED_COMPARISONS = 19248
EXPECTED_GENUINE = 1992
EXPECTED_IMPOSTOR = 17256
EXPECTED_PROBES = 4631
EXPECTED_REFERENCES = 872
EXPECTED_ELIGIBILITY_RULE = (
    "Both reference and probe images must have successful embedding extraction "
    "in all three pipelines (A, B and C)."
)
VALID_STATUSES = {"SUCCESS", "NO_FACE", "MULTIPLE_FACES", "EXTRACTION_ERROR"}
PAIR_COLUMNS = [
    "PairID", "Split", "ComparisonType", "ReferenceIdentity", "ReferenceImage",
    "ProbeIdentity", "ProbeImage", "ExpectedOutcome",
]


def normalise_path(value):
    return str(value).replace("/", "\\").strip()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pairs(path):
    pairs = []
    with open(path, "r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = [column for column in PAIR_COLUMNS if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Comparison CSV is missing columns: {missing}")
        seen = set()
        for row in reader:
            if row["Split"] != "Test":
                raise ValueError(f"Unexpected split for pair {row['PairID']}")
            pair_id = row["PairID"]
            if not pair_id or pair_id in seen:
                raise ValueError(f"Missing or duplicate PairID: {pair_id}")
            seen.add(pair_id)
            expected = {"Genuine": "Accept", "Impostor": "Reject"}.get(row["ComparisonType"])
            if expected is None or row["ExpectedOutcome"] != expected:
                raise ValueError(f"Invalid comparison type/outcome in pair {pair_id}")
            row["ReferenceImage"] = normalise_path(row["ReferenceImage"])
            row["ProbeImage"] = normalise_path(row["ProbeImage"])
            if not row["ReferenceImage"] or not row["ProbeImage"]:
                raise ValueError(f"Missing image path in pair {pair_id}")
            pairs.append(row)
    genuine = sum(row["ComparisonType"] == "Genuine" for row in pairs)
    impostor = sum(row["ComparisonType"] == "Impostor" for row in pairs)
    if (len(pairs), genuine, impostor) != (EXPECTED_COMPARISONS, EXPECTED_GENUINE, EXPECTED_IMPOSTOR):
        raise ValueError(
            f"Unexpected comparison distribution: total={len(pairs)}, "
            f"genuine={genuine}, impostor={impostor}"
        )
    probes = {row["ProbeImage"] for row in pairs}
    references = {row["ReferenceImage"] for row in pairs}
    if len(probes) != EXPECTED_PROBES or len(references) != EXPECTED_REFERENCES:
        raise ValueError(f"Unexpected unique image counts: probes={len(probes)}, references={len(references)}")
    return pairs, probes, references


def load_calibration(pipeline_id, calibration_dir):
    path = calibration_dir / f"pipeline_{pipeline_id}_calibration.json"
    with open(path, "r", encoding="utf-8") as stream:
        data = json.load(stream)
    result = data.get("result", {})
    if data.get("calibration_split") != "Development":
        raise ValueError(f"Pipeline {pipeline_id} calibration is not Development data")
    if result.get("pipeline_id") != pipeline_id or result.get("distance_metric") != "cosine":
        raise ValueError(f"Invalid calibration metadata for Pipeline {pipeline_id}")
    if data.get("comparison_set_eligibility_rule") != EXPECTED_ELIGIBILITY_RULE:
        raise ValueError(f"Unexpected calibration eligibility rule in {path}")
    threshold = float(result["threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 2:
        raise ValueError(f"Invalid threshold for Pipeline {pipeline_id}")
    return {
        "threshold": threshold,
        "calibration_timestamp_utc": data.get("calibration_timestamp_utc"),
        "calibration_csv": data.get("comparison_csv"),
        "calibration_csv_sha256": data.get("comparison_csv_sha256"),
        "calibration_split": data.get("calibration_split"),
    }


def load_audit_records(status_path, expected_count, pipeline_id, label):
    records = {}
    with open(status_path, "r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            image_path = normalise_path(item["image_path"])
            if image_path in records:
                raise ValueError(f"Duplicate path in {label} Pipeline {pipeline_id}: {image_path}")
            if item.get("status") not in VALID_STATUSES:
                raise ValueError(f"Invalid status in {label} Pipeline {pipeline_id}, line {line_number}")
            records[image_path] = item
    if len(records) != expected_count:
        raise ValueError(
            f"{label} Pipeline {pipeline_id}: expected {expected_count} records, found {len(records)}"
        )
    return records


def load_embedding_file(path, records, dimensions, pipeline_id, label):
    successful = [item for item in records.values() if item.get("status") == "SUCCESS"]
    expected_size = len(successful) * dimensions * 4
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"{label} Pipeline {pipeline_id}: embedding file size mismatch; "
            f"expected {expected_size}, found {actual_size}"
        )
    expected_offsets = set(range(0, expected_size, dimensions * 4))
    actual_offsets = set()
    for item in successful:
        offset = item.get("embedding_offset")
        if not isinstance(offset, int) or offset < 0 or offset % 4:
            raise ValueError(f"Invalid embedding offset in {label} Pipeline {pipeline_id}")
        if item.get("embedding_dimensions") != dimensions:
            raise ValueError(f"Invalid embedding dimensions in {label} Pipeline {pipeline_id}")
        if offset + dimensions * 4 > actual_size:
            raise ValueError(f"Embedding offset exceeds file size in {label} Pipeline {pipeline_id}")
        actual_offsets.add(offset)
    if actual_offsets != expected_offsets:
        raise ValueError(f"Incomplete or duplicated embedding offsets in {label} Pipeline {pipeline_id}")
    return np.memmap(path, dtype=np.float32, mode="r") if expected_size else None


def load_clean_references(pipeline_id, clean_dir, reference_paths, pair_csv_hash):
    config = PIPELINES[pipeline_id]
    metadata_path = clean_dir / f"pipeline_{pipeline_id}_metadata.json"
    status_path = clean_dir / f"pipeline_{pipeline_id}_status.jsonl"
    embedding_path = clean_dir / f"pipeline_{pipeline_id}_embeddings.f32"
    with open(metadata_path, "r", encoding="utf-8") as stream:
        metadata = json.load(stream)
    if metadata.get("split") != "Test" or metadata.get("pipeline_id") != pipeline_id:
        raise ValueError(f"Invalid clean Test audit metadata for Pipeline {pipeline_id}")
    if metadata.get("embedding_dimensions") != config["dimensions"]:
        raise ValueError(f"Unexpected clean embedding dimensions for Pipeline {pipeline_id}")
    records = load_audit_records(status_path, 7450, pipeline_id, "Clean Test")
    success_count = sum(item.get("status") == "SUCCESS" for item in records.values())
    if success_count != config["clean_success"]:
        raise ValueError(f"Unexpected clean success count for Pipeline {pipeline_id}: {success_count}")
    embeddings = load_embedding_file(embedding_path, records, config["dimensions"], pipeline_id, "Clean Test")
    selected = {}
    for image_path in reference_paths:
        item = records.get(image_path)
        if item is None or item.get("status") != "SUCCESS":
            raise ValueError(f"Clean reference is not SUCCESS in Pipeline {pipeline_id}: {image_path}")
        offset = item["embedding_offset"] // 4
        vector = embeddings[offset:offset + config["dimensions"]]
        if len(vector) != config["dimensions"] or not np.isfinite(vector).all():
            raise ValueError(f"Invalid clean reference embedding in Pipeline {pipeline_id}: {image_path}")
        selected[image_path] = vector.tolist()
    if len(selected) != EXPECTED_REFERENCES:
        raise ValueError(f"Pipeline {pipeline_id}: did not load exactly {EXPECTED_REFERENCES} clean references")
    return selected


def load_degraded_probes(pipeline_id, condition, degraded_dir, probe_paths, pair_csv_hash):
    config = PIPELINES[pipeline_id]
    folder = degraded_dir / f"pipeline_{pipeline_id}" / condition
    metadata_path = folder / "metadata.json"
    status_path = folder / "status.jsonl"
    embedding_path = folder / "embeddings.f32"
    summary_path = folder / "summary.json"
    for path in (metadata_path, status_path, embedding_path, summary_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing degraded audit file: {path}")
    with open(metadata_path, "r", encoding="utf-8") as stream:
        metadata = json.load(stream)
    if metadata.get("pipeline_id") != pipeline_id or metadata.get("condition") != condition:
        raise ValueError(f"Incorrect degraded audit metadata: {metadata_path}")
    if (
        metadata.get("split") != "Test"
        or metadata.get("selected_probe_count") != EXPECTED_PROBES
        or metadata.get("condition_probe_count") != EXPECTED_PROBES
    ):
        raise ValueError(f"Unexpected split/probe count in {metadata_path}")
    if metadata.get("pair_csv_sha256") != pair_csv_hash:
        raise ValueError(f"Degraded audit was generated from a different comparison CSV: {metadata_path}")
    if metadata.get("expected_embedding_dimensions") != config["dimensions"]:
        raise ValueError(f"Unexpected degraded embedding dimensions in {metadata_path}")
    # The complete status file is the authoritative per-image completion record.
    # Its exact record count is checked below; the summary is required to exist
    # as a companion audit artifact but its display-field names are not assumed.
    records = load_audit_records(status_path, EXPECTED_PROBES, pipeline_id, f"Degraded {condition}")
    if set(records) != set(probe_paths):
        missing = len(set(probe_paths) - set(records))
        extra = len(set(records) - set(probe_paths))
        raise ValueError(f"Probe path mismatch for Pipeline {pipeline_id}/{condition}: missing={missing}, extra={extra}")
    embeddings = load_embedding_file(embedding_path, records, config["dimensions"], pipeline_id, f"Degraded {condition}")
    return records, embeddings


def calculate_metrics(tp, fp, tn, fn):
    def div(n, d):
        return n / d if d else None
    far = div(fp, fp + tn)
    frr = div(fn, fn + tp)
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    specificity = div(tn, tn + fp)
    accuracy = div(tp + tn, tp + fp + tn + fn)
    f1 = div(2 * tp, 2 * tp + fp + fn)
    balanced = (recall + specificity) / 2 if recall is not None and specificity is not None else None
    return {
        "true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn,
        "far": far, "frr": frr, "accuracy": accuracy, "precision": precision,
        "recall": recall, "specificity": specificity, "f1_score": f1,
        "balanced_accuracy": balanced,
    }


def evaluate_condition(condition, selected_pipelines, pairs, probes, references,
                       clean_refs, calibration, clean_dir, degraded_dir, output_dir,
                       pair_csv, pair_csv_hash):
    predictions_path = output_dir / f"{condition}_predictions.csv"
    summary_path = output_dir / f"{condition}_summary.json"
    if predictions_path.exists() or summary_path.exists():
        raise FileExistsError(
            f"Output already exists for {condition}: {output_dir}. "
            "Preserve existing results and choose a new output directory for a rerun."
        )

    pipeline_data = {}
    results = {}
    for pipeline_id in selected_pipelines:
        records, embeddings = load_degraded_probes(
            pipeline_id, condition, degraded_dir, probes, pair_csv_hash
        )
        statuses = Counter(item["status"] for item in records.values())
        config = PIPELINES[pipeline_id]
        pipeline_data[pipeline_id] = {
            "records": records,
            "embeddings": embeddings,
            "dimensions": config["dimensions"],
            "references": clean_refs[pipeline_id],
            "threshold": calibration[pipeline_id]["threshold"],
        }
        results[pipeline_id] = {
            "pipeline_name": config["name"],
            "threshold": calibration[pipeline_id]["threshold"],
            "threshold_source": calibration[pipeline_id],
            "unique_probe_status_counts": {status: statuses.get(status, 0) for status in sorted(VALID_STATUSES)},
            "unique_probes": len(records),
            "pre_retry_manual_assistance_probes": EXPECTED_PROBES - statuses.get("SUCCESS", 0),
            "pre_retry_manual_assistance_rate": (EXPECTED_PROBES - statuses.get("SUCCESS", 0)) / EXPECTED_PROBES,
            "successful_extraction_comparisons": 0,
            "extraction_failure_comparisons": 0,
            "conditional_confusion_matrix": {"true_positive": 0, "false_positive": 0, "true_negative": 0, "false_negative": 0},
            "end_to_end_confusion_matrix": {"true_positive": 0, "false_positive": 0, "true_negative": 0, "false_negative": 0},
        }

    prediction_rows = []
    for index, pair in enumerate(pairs, start=1):
        row = {
            "PairID": pair["PairID"], "Split": pair["Split"],
            "ComparisonType": pair["ComparisonType"],
            "ReferenceIdentity": pair["ReferenceIdentity"],
            "ReferenceImage": pair["ReferenceImage"],
            "ProbeIdentity": pair["ProbeIdentity"],
            "ProbeImage": pair["ProbeImage"],
            "ExpectedOutcome": pair["ExpectedOutcome"],
        }
        for pipeline_id in selected_pipelines:
            data = pipeline_data[pipeline_id]
            metrics = results[pipeline_id]
            probe_record = data["records"].get(pair["ProbeImage"])
            if probe_record is None:
                raise ValueError(f"Probe missing from degraded audit: {pair['ProbeImage']}")
            status = probe_record["status"]
            prefix = f"Pipeline_{pipeline_id}"
            row[f"{prefix}_ProbeExtractionStatus"] = status
            row[f"{prefix}_Threshold"] = data["threshold"]
            row[f"{prefix}_Distance"] = None
            row[f"{prefix}_MatcherPredictedOutcome"] = "NotRun"
            row[f"{prefix}_OperationalOutcome"] = "ManualReview" if status != "SUCCESS" else None

            if status == "SUCCESS":
                offset = probe_record["embedding_offset"] // 4
                probe_vector = data["embeddings"][offset:offset + data["dimensions"]]
                if len(probe_vector) != data["dimensions"] or not np.isfinite(probe_vector).all():
                    raise ValueError(f"Invalid degraded embedding for {pair['ProbeImage']} in Pipeline {pipeline_id}")
                reference_vector = data["references"].get(pair["ReferenceImage"])
                if reference_vector is None:
                    raise ValueError(f"Clean reference embedding missing: {pair['ReferenceImage']}")
                comparison = verify_embeddings(reference_vector, probe_vector.tolist(), data["threshold"])
                accepted = bool(comparison["is_match"])
                predicted = "Accept" if accepted else "Reject"
                row[f"{prefix}_Distance"] = comparison["distance"]
                row[f"{prefix}_MatcherPredictedOutcome"] = predicted
                row[f"{prefix}_OperationalOutcome"] = "AutomaticAccept" if accepted else "AutomaticReject"
                metrics["successful_extraction_comparisons"] += 1
                cm = metrics["conditional_confusion_matrix"]
                e2e = metrics["end_to_end_confusion_matrix"]
                if pair["ComparisonType"] == "Genuine":
                    cm["true_positive" if accepted else "false_negative"] += 1
                    e2e["true_positive" if accepted else "false_negative"] += 1
                else:
                    cm["false_positive" if accepted else "true_negative"] += 1
                    e2e["false_positive" if accepted else "true_negative"] += 1
            else:
                metrics["extraction_failure_comparisons"] += 1
                # No embedding means no automatic acceptance. For operational
                # metrics, this is a non-acceptance/manual-review outcome.
                if pair["ComparisonType"] == "Genuine":
                    metrics["end_to_end_confusion_matrix"]["false_negative"] += 1
                else:
                    metrics["end_to_end_confusion_matrix"]["true_negative"] += 1
        prediction_rows.append(row)
        if index % 5000 == 0:
            print(f"  {condition}: processed {index:,}/{len(pairs):,} comparisons", flush=True)

    for pipeline_id in selected_pipelines:
        metrics = results[pipeline_id]
        cm = metrics["conditional_confusion_matrix"]
        e2e = metrics["end_to_end_confusion_matrix"]
        metrics["conditional_matcher_metrics"] = calculate_metrics(
            cm["true_positive"], cm["false_positive"], cm["true_negative"], cm["false_negative"]
        )
        metrics["end_to_end_operational_metrics"] = calculate_metrics(
            e2e["true_positive"], e2e["false_positive"], e2e["true_negative"], e2e["false_negative"]
        )
        metrics["conditional_matcher_metrics"]["comparison_count"] = metrics["successful_extraction_comparisons"]
        metrics["end_to_end_operational_metrics"]["comparison_count"] = len(pairs)
        metrics["extraction_failure_comparisons"] = len(pairs) - metrics["successful_extraction_comparisons"]

    timestamp = datetime.now(timezone.utc).isoformat()
    summary = {
        "evaluation_timestamp_utc": timestamp,
        "evaluation_split": "Test",
        "dataset": "Original LFW with simulated image degradation",
        "condition": condition,
        "comparison_csv": pair_csv.name,
        "comparison_csv_sha256": pair_csv_hash,
        "total_comparisons": len(pairs),
        "genuine_comparisons": EXPECTED_GENUINE,
        "impostor_comparisons": EXPECTED_IMPOSTOR,
        "unique_degraded_probe_images": EXPECTED_PROBES,
        "unique_clean_reference_images": EXPECTED_REFERENCES,
        "reference_condition": "Original clean LFW; unchanged enrolment/reference images",
        "probe_condition": condition,
        "positive_class": "Genuine comparison accepted",
        "threshold_policy": "Fixed thresholds calibrated on Development data; no Test-set threshold adjustment.",
        "conditional_metric_definition": "Matcher metrics use only comparison pairs whose degraded probe extraction succeeded.",
        "end_to_end_metric_definition": (
            "Automatic acceptance requires successful extraction and a match. A failed extraction is not automatically accepted; "
            "for operational FAR/FRR calculations it is counted as non-acceptance, and is separately reported as requiring manual assistance before retry."
        ),
        "manual_assistance_definition": "Unique degraded probes with a non-SUCCESS extraction status divided by 4,631; measured before any retry.",
        "metrics": results,
        "statistical_note": (
            "Comparison pairs may share identities and images. Pair-level metrics should not be interpreted as if all comparisons were statistically independent. "
            "The common Test set is restricted to images successfully extracted by all three pipelines under the clean condition."
        ),
    }

    if not prediction_rows:
        raise ValueError("No prediction rows were generated")
    fields = list(prediction_rows[0].keys())
    temporary_csv = predictions_path.with_suffix(".csv.tmp")
    with open(temporary_csv, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(prediction_rows)
    temporary_csv.replace(predictions_path)

    temporary_json = summary_path.with_suffix(".json.tmp")
    with open(temporary_json, "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=4)
        stream.write("\n")
    temporary_json.replace(summary_path)

    print(f"\nCompleted {condition}.", flush=True)
    for pipeline_id in selected_pipelines:
        metrics = results[pipeline_id]
        conditional = metrics["conditional_matcher_metrics"]
        end_to_end = metrics["end_to_end_operational_metrics"]
        print(
            f"Pipeline {pipeline_id}: SUCCESS probes="
            f"{metrics['unique_probe_status_counts']['SUCCESS']:,}/{EXPECTED_PROBES:,}; "
            f"pre-retry manual assistance={metrics['pre_retry_manual_assistance_rate']:.2%}; "
            f"conditional FAR={conditional['far']:.2%}, FRR={conditional['frr']:.2%}; "
            f"end-to-end FAR={end_to_end['far']:.2%}, FRR={end_to_end['frr']:.2%}",
            flush=True,
        )
    print(f"Saved: {predictions_path}", flush=True)
    print(f"Saved: {summary_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate degraded Test probes using clean references and fixed Development thresholds."
    )
    parser.add_argument("--pair-csv", type=Path, default=DEFAULT_PAIR_CSV)
    parser.add_argument("--clean-audit-dir", type=Path, default=DEFAULT_CLEAN_AUDIT_DIR)
    parser.add_argument("--degraded-audit-dir", type=Path, default=DEFAULT_DEGRADED_AUDIT_DIR)
    parser.add_argument("--calibration-dir", type=Path, default=DEFAULT_CALIBRATION_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pipeline", choices=list(PIPELINES), help="Run one pipeline; requires --condition.")
    parser.add_argument("--condition", choices=CONDITIONS, help="Run one condition (all pipelines unless --pipeline is supplied).")
    args = parser.parse_args()

    if args.pipeline and not args.condition:
        parser.error("--pipeline requires --condition so a smoke test cannot accidentally start a full run.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pairs, probes, references = load_pairs(args.pair_csv)
    pair_hash = sha256(args.pair_csv)
    print(
        f"Validated {len(pairs):,} Test comparisons; {len(probes):,} probes; "
        f"{len(references):,} references.", flush=True
    )

    selected_pipelines = [args.pipeline] if args.pipeline else list(PIPELINES)
    selected_conditions = [args.condition] if args.condition else CONDITIONS

    calibration = {}
    clean_refs = {}
    for pipeline_id in selected_pipelines:
        calibration[pipeline_id] = load_calibration(pipeline_id, args.calibration_dir)
        clean_refs[pipeline_id] = load_clean_references(
            pipeline_id, args.clean_audit_dir, references, pair_hash
        )
        print(
            f"Pipeline {pipeline_id}: loaded {len(clean_refs[pipeline_id])} clean reference embeddings; "
            f"fixed Development threshold={calibration[pipeline_id]['threshold']:.10f}",
            flush=True,
        )

    for condition in selected_conditions:
        evaluate_condition(
            condition, selected_pipelines, pairs, probes, references,
            clean_refs, calibration, args.clean_audit_dir, args.degraded_audit_dir,
            args.output_dir, args.pair_csv, pair_hash,
        )

    print("\nDEGRADED TEST EVALUATION FINISHED", flush=True)


if __name__ == "__main__":
    main()
