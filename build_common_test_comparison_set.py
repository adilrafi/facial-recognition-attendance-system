
import csv
import json
import struct
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent

PAIR_CSV = (
    REPO_ROOT
    / "methodology_preparation"
    / "03_dataset_split"
    / "12_all_comparison_pairs.csv"
)

AUDIT_DIR = (
    REPO_ROOT
    / "methodology_preparation"
    / "07_threshold_calibration"
    / "local_output"
    / "test_image_audit"
)

OUTPUT_DIR = (
    REPO_ROOT
    / "methodology_preparation"
    / "07_threshold_calibration"
    / "local_output"
    / "common_test_comparison_set"
)

PIPELINES = {
    "A": {"dimensions": 512},
    "B": {"dimensions": 4096},
    "C": {"dimensions": 512},
}

VALID_STATUSES = {
    "SUCCESS",
    "NO_FACE",
    "MULTIPLE_FACES",
    "EXTRACTION_ERROR",
}

REQUIRED_PAIR_COLUMNS = {
    "PairID",
    "Split",
    "ComparisonType",
    "ReferenceIdentity",
    "ReferenceImage",
    "ProbeIdentity",
    "ProbeImage",
    "ExpectedOutcome",
}


def normalise_path(value):
    """Normalise Windows and POSIX separators for consistent matching."""
    return str(value).strip().replace("\\", "/")


def load_audit(pipeline_id):
    """Load and validate one pipeline's image audit."""

    status_file = AUDIT_DIR / f"pipeline_{pipeline_id}_status.jsonl"
    embedding_file = AUDIT_DIR / f"pipeline_{pipeline_id}_embeddings.f32"

    if not status_file.is_file():
        raise FileNotFoundError(f"Missing status file: {status_file}")

    if not embedding_file.is_file():
        raise FileNotFoundError(f"Missing embedding file: {embedding_file}")

    records = {}

    with status_file.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in Pipeline {pipeline_id}, "
                    f"line {line_number}: {exc}"
                ) from exc

            required = {
                "image_path",
                "status",
                "embedding_offset",
                "embedding_dimensions",
                "error",
            }

            missing = required - set(record)

            if missing:
                raise ValueError(
                    f"Pipeline {pipeline_id}, line {line_number}: "
                    f"missing fields {sorted(missing)}"
                )

            image_path = normalise_path(record["image_path"])
            status = record["status"]

            if not image_path:
                raise ValueError(
                    f"Pipeline {pipeline_id}: empty image path "
                    f"at line {line_number}"
                )

            if status not in VALID_STATUSES:
                raise ValueError(
                    f"Pipeline {pipeline_id}: unexpected status "
                    f"{status!r} at line {line_number}"
                )

            if image_path in records:
                raise ValueError(
                    f"Pipeline {pipeline_id}: duplicate image path "
                    f"{image_path}"
                )

            
            if status == "SUCCESS":
                dimensions = int(record["embedding_dimensions"])
                offset = int(record["embedding_offset"])

                expected_dimensions = PIPELINES[pipeline_id]["dimensions"]

                if dimensions != expected_dimensions:
                    raise ValueError(
                        f"Pipeline {pipeline_id}: unexpected dimensions "
                        f"for {image_path}: {dimensions}"
                    )

                if offset < 0:
                    raise ValueError(
                        f"Pipeline {pipeline_id}: negative embedding "
                        f"offset for {image_path}"
                    )
            else:
                # Failed extractions do not have embeddings.
                dimensions = None
                offset = None

            records[image_path] = {
                "status": status,
                "embedding_offset": offset,
                "embedding_dimensions": dimensions,
                "error": record.get("error", ""),
            }

    if len(records) != 7450:
        raise ValueError(
            f"Pipeline {pipeline_id}: expected 7450 audit records, "
            f"found {len(records)}"
        )

    # Confirm that successful embeddings occupy the expected
    # consecutive positions in the float32 binary file.
    expected_offset = 0
    success_count = 0

    for image_path, record in records.items():
        if record["status"] != "SUCCESS":
            continue

        if record["embedding_offset"] != expected_offset:
            raise ValueError(
                f"Pipeline {pipeline_id}: unexpected embedding offset "
                f"for {image_path}. Expected {expected_offset}, "
                f"found {record['embedding_offset']}"
            )

        expected_offset += (
            PIPELINES[pipeline_id]["dimensions"] * 4
        )
        success_count += 1

    actual_size = embedding_file.stat().st_size
    expected_size = expected_offset

    if actual_size != expected_size:
        raise ValueError(
            f"Pipeline {pipeline_id}: embedding file size mismatch. "
            f"Expected {expected_size}, found {actual_size}"
        )

    # Check that all stored float32 values are finite.
    with embedding_file.open("rb") as file:
        for index in range(success_count):
            values = struct.unpack(
                "<" + "f" * PIPELINES[pipeline_id]["dimensions"],
                file.read(PIPELINES[pipeline_id]["dimensions"] * 4),
            )

            if not all(
                value == value and abs(value) != float("inf")
                for value in values
            ):
                raise ValueError(
                    f"Pipeline {pipeline_id}: non-finite embedding "
                    f"values found at embedding index {index}"
                )

    print(
        f"Pipeline {pipeline_id}: validated "
        f"{len(records)} records, {success_count} embeddings"
    )

    return records



def load_test_pairs():
    """Load only Test comparisons from the original pair CSV."""

    if not PAIR_CSV.is_file():
        raise FileNotFoundError(f"Missing comparison CSV: {PAIR_CSV}")

    with PAIR_CSV.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("Comparison CSV has no header")

        missing = REQUIRED_PAIR_COLUMNS - set(reader.fieldnames)

        if missing:
            raise ValueError(
                f"Comparison CSV is missing columns: {sorted(missing)}"
            )

        all_rows = list(reader)

    test_rows = [
        row for row in all_rows
        if row["Split"].strip() == "Test"
    ]

    if not test_rows:
        raise ValueError("No Test comparisons found")

    pair_ids = [row["PairID"] for row in test_rows]

    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError("Duplicate PairID found in test data")

    print(f"All comparison rows: {len(all_rows)}")
    print(f"Test comparisons: {len(test_rows)}")

    return test_rows



def main():
    print("=" * 65)
    print("COMMON TEST COMPARISON SET CONSTRUCTION")
    print("=" * 65)

    # Refuse to overwrite previous outputs.
    output_files = [
        OUTPUT_DIR / "common_test_pairs.csv",
        OUTPUT_DIR / "excluded_test_pairs.csv",
        OUTPUT_DIR / "image_eligibility_summary.csv",
        OUTPUT_DIR / "common_set_summary.json",
    ]

    existing = [path for path in output_files if path.exists()]

    if existing:
        raise FileExistsError(
            "Output files already exist. Review them before "
            "choosing a new output directory:\n"
            + "\n".join(str(path) for path in existing)
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load and independently validate the three audit files.
    audits = {
        pipeline_id: load_audit(pipeline_id)
        for pipeline_id in PIPELINES
    }

    # Load the original Test comparisons.
    test_rows = load_test_pairs()

    # Build the expected set of unique image paths.
    expected_images = set()

    for row in test_rows:
        expected_images.add(normalise_path(row["ReferenceImage"]))
        expected_images.add(normalise_path(row["ProbeImage"]))

    if len(expected_images) != 7450:
        raise ValueError(
            f"Expected 7450 unique Test images, "
            f"found {len(expected_images)}"
        )

    # Every pipeline must audit exactly the same image paths.
    for pipeline_id, audit in audits.items():
        actual_images = set(audit)

        missing = expected_images - actual_images
        unexpected = actual_images - expected_images

        if missing or unexpected:
            raise ValueError(
                f"Pipeline {pipeline_id} image-set mismatch. "
                f"Missing: {len(missing)}, "
                f"unexpected: {len(unexpected)}"
            )

    print("\nAll three audits cover the same 7,450 Test images.")

    # Construct an image-level eligibility report.
    image_rows = []

    for image_path in sorted(expected_images):
        row = {"ImagePath": image_path}
        all_success = True

        for pipeline_id in PIPELINES:
            status = audits[pipeline_id][image_path]["status"]
            row[f"Pipeline_{pipeline_id}_Status"] = status

            if status != "SUCCESS":
                all_success = False

        row["Eligible_All_Pipelines"] = all_success
        image_rows.append(row)

    eligible_images = {
        row["ImagePath"]
        for row in image_rows
        if row["Eligible_All_Pipelines"]
    }

    # Classify every original Test comparison.
    common_rows = []
    excluded_rows = []

    exclusion_reasons = Counter()

    for original_row in test_rows:
        row = dict(original_row)

        reference = normalise_path(row["ReferenceImage"])
        probe = normalise_path(row["ProbeImage"])

        reference_statuses = {
            pipeline_id: audits[pipeline_id][reference]["status"]
            for pipeline_id in PIPELINES
        }

        probe_statuses = {
            pipeline_id: audits[pipeline_id][probe]["status"]
            for pipeline_id in PIPELINES
        }

        for pipeline_id in PIPELINES:
            row[f"Reference_Pipeline_{pipeline_id}_Status"] = (
                reference_statuses[pipeline_id]
            )
            row[f"Probe_Pipeline_{pipeline_id}_Status"] = (
                probe_statuses[pipeline_id]
            )

        reference_eligible = reference in eligible_images
        probe_eligible = probe in eligible_images

        row["Reference_Eligible_All_Pipelines"] = reference_eligible
        row["Probe_Eligible_All_Pipelines"] = probe_eligible

        if reference_eligible and probe_eligible:
            row["ExclusionReason"] = ""
            common_rows.append(row)
            continue

        reasons = []

        if not reference_eligible:
            reasons.append("REFERENCE_NOT_SUCCESS_ALL_PIPELINES")

        if not probe_eligible:
            reasons.append("PROBE_NOT_SUCCESS_ALL_PIPELINES")

        reason = ";".join(reasons)
        row["ExclusionReason"] = reason
        excluded_rows.append(row)

        exclusion_reasons[reason] += 1

    # Write CSV files without changing the original comparison data.
    def write_csv(path, rows):
        if not rows:
            raise ValueError(f"Refusing to write empty CSV: {path}")

        with path.open(
            "w", encoding="utf-8-sig", newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(rows)

    write_csv(
        OUTPUT_DIR / "common_test_pairs.csv",
        common_rows,
    )

    write_csv(
        OUTPUT_DIR / "excluded_test_pairs.csv",
        excluded_rows,
    )

    write_csv(
        OUTPUT_DIR / "image_eligibility_summary.csv",
        image_rows,
    )

    # Summarise image-level status counts.
    image_status_counts = {}

    for pipeline_id in PIPELINES:
        counts = Counter(
            record["status"]
            for record in audits[pipeline_id].values()
        )

        image_status_counts[pipeline_id] = dict(counts)

    summary = {
        "split": "Test",
        "test_comparisons_original": len(test_rows),
        "unique_test_images": len(expected_images),
        "images_successful_in_all_pipelines": len(eligible_images),
        "test_comparisons_in_common_set": len(common_rows),
        "test_comparisons_excluded": len(excluded_rows),
        "pipeline_image_status_counts": image_status_counts,
        "exclusion_reason_counts": dict(exclusion_reasons),
        "rule": (
            "A comparison is included only when both its reference "
            "and probe images have SUCCESS status in Pipelines A, B "
            "and C."
        ),
        "test_data_used": True,
    }

    summary_path = OUTPUT_DIR / "common_set_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("COMMON TEST SET CONSTRUCTION COMPLETE")
    print("=" * 65)

    print(f"Test comparisons: {len(test_rows)}")
    print(f"Unique Test images: {len(expected_images)}")
    print(f"Images successful in all pipelines: {len(eligible_images)}")
    print(f"Common comparisons: {len(common_rows)}")
    print(f"Excluded comparisons: {len(excluded_rows)}")

    print("\nExclusion reasons:")
    for reason, count in sorted(exclusion_reasons.items()):
        print(f"  {reason}: {count}")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nTest data used: Yes")


if __name__ == "__main__":
    main()
