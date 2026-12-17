
"""
Threshold calibration module for the dissertation.

Calibrates one cosine-distance threshold per face-verification
pipeline using development comparisons only.

Threshold selection uses the empirical Equal Error Rate (EER)
criterion. Test comparisons are not used for calibration.
"""

import csv
import math
from pathlib import Path
from typing import Any

from src.models.face_pipeline import (
    extract_embedding,
    get_pipeline_config,
)
from src.models.face_comparison import cosine_distance


REQUIRED_COLUMNS = {
    "PairID",
    "Split",
    "ComparisonType",
    "ReferenceIdentity",
    "ReferenceImage",
    "ProbeIdentity",
    "ProbeImage",
    "ExpectedOutcome",
}



def load_comparison_pairs(
    pair_csv: str | Path,
    split: str,
) -> list[dict[str, str]]:
    """
    Load and validate comparisons for one specified dataset split.

    Supported splits are Development and Test.
    """

    if split not in {"Development", "Test"}:
        raise ValueError(
            "Split must be either 'Development' or 'Test'."
        )

    pair_csv = Path(pair_csv)

    if not pair_csv.is_file():
        raise FileNotFoundError(
            f"Comparison CSV does not exist: {pair_csv}"
        )

    selected_pairs = []
    seen_pair_ids = set()

    with pair_csv.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError("Comparison CSV has no header.")

        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames)

        if missing_columns:
            raise ValueError(
                f"Comparison CSV is missing columns: "
                f"{sorted(missing_columns)}"
            )

        for row in reader:

            if row["Split"].strip() != split:
                continue

            pair_id = row["PairID"].strip()
            comparison_type = row["ComparisonType"].strip()
            expected_outcome = row["ExpectedOutcome"].strip()

            if not pair_id:
                raise ValueError(
                    f"A {split} comparison has an empty PairID."
                )

            if pair_id in seen_pair_ids:
                raise ValueError(
                    f"Duplicate {split} PairID: {pair_id}"
                )

            seen_pair_ids.add(pair_id)

            if comparison_type not in {"Genuine", "Impostor"}:
                raise ValueError(
                    f"Invalid comparison type in {pair_id}."
                )

            if expected_outcome not in {"Accept", "Reject"}:
                raise ValueError(
                    f"Invalid expected outcome in {pair_id}."
                )

            reference_identity = row["ReferenceIdentity"].strip()
            probe_identity = row["ProbeIdentity"].strip()

            if not reference_identity or not probe_identity:
                raise ValueError(
                    f"Missing identity information in {pair_id}."
                )

            if comparison_type == "Genuine":
                if reference_identity != probe_identity:
                    raise ValueError(
                        f"Genuine comparison has different identities: "
                        f"{pair_id}"
                    )

                if expected_outcome != "Accept":
                    raise ValueError(
                        f"Genuine comparison has incorrect expected "
                        f"outcome: {pair_id}"
                    )

            else:
                if reference_identity == probe_identity:
                    raise ValueError(
                        f"Impostor comparison has the same identity: "
                        f"{pair_id}"
                    )

                if expected_outcome != "Reject":
                    raise ValueError(
                        f"Impostor comparison has incorrect expected "
                        f"outcome: {pair_id}"
                    )

            if not row["ReferenceImage"].strip():
                raise ValueError(
                    f"Missing reference image in {pair_id}."
                )

            if not row["ProbeImage"].strip():
                raise ValueError(
                    f"Missing probe image in {pair_id}."
                )

            selected_pairs.append(row)

    genuine_count = sum(
        row["ComparisonType"] == "Genuine"
        for row in selected_pairs
    )

    impostor_count = sum(
        row["ComparisonType"] == "Impostor"
        for row in selected_pairs
    )

    if genuine_count == 0 or impostor_count == 0:
        raise ValueError(
            f"{split} data must contain both genuine "
            "and impostor comparisons."
        )

    return selected_pairs


def load_development_pairs(
    pair_csv: str | Path,
) -> list[dict[str, str]]:
    """
    Load Development comparisons for threshold calibration.

    Test records are never used for calibration.
    """

    return load_comparison_pairs(
        pair_csv=pair_csv,
        split="Development",
    )


def resolve_image_path(
    dataset_root: str | Path,
    relative_path: str,
) -> Path:
    """
    Resolve an image path and prevent paths outside the dataset root.
    """

    dataset_root = Path(dataset_root).resolve()
    image_path = (dataset_root / relative_path).resolve()

    if not image_path.is_relative_to(dataset_root):
        raise ValueError(
            f"Image path is outside the dataset directory: "
            f"{relative_path}"
        )

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image file does not exist: {image_path}"
        )

    return image_path


def select_eer_threshold(
    genuine_distances: list[float],
    impostor_distances: list[float],
) -> dict[str, float]:
    """
    Select the closest empirical FAR-FRR operating point.

    A pair is accepted when distance <= threshold.

    The returned EER estimate is the average of FAR and FRR
    at the selected discrete threshold. It is not an
    interpolated Equal Error Rate.

    Candidate thresholds include:
        - 0.0 and 2.0
        - Midpoints between consecutive observed distances

    Selection rule:
        1. Minimise the absolute difference between FAR and FRR.
        2. If tied, minimise the average of FAR and FRR.
        3. If still tied, select the lower threshold.

    This produces an empirical operating point, not a
    statistically independent estimate of generalisation.
    """

    if not genuine_distances or not impostor_distances:
        raise ValueError(
            "Both genuine and impostor distances are required."
        )

    all_distances = genuine_distances + impostor_distances

    if any(
        not math.isfinite(distance) or not 0.0 <= distance <= 2.0
        for distance in all_distances
    ):
        raise ValueError(
            "Distances must be finite values between 0 and 2."
        )

    observed_distances = sorted(set(all_distances))

    candidates = {0.0, 2.0}

    for index in range(len(observed_distances) - 1):
        midpoint = (
            observed_distances[index]
            + observed_distances[index + 1]
        ) / 2.0

        candidates.add(midpoint)

    best_result = None

    for threshold in sorted(candidates):

        false_acceptances = sum(
            distance <= threshold
            for distance in impostor_distances
        )

        false_rejections = sum(
            distance > threshold
            for distance in genuine_distances
        )

        far = false_acceptances / len(impostor_distances)
        frr = false_rejections / len(genuine_distances)

        eer = (far + frr) / 2.0

        result = {
            "threshold": threshold,
            "far": far,
            "frr": frr,
            "eer_estimate": eer,
            "absolute_error_difference": abs(far - frr),
        }

        if best_result is None:
            best_result = result
            continue

        current_key = (
            result["absolute_error_difference"],
            result["eer_estimate"],
            result["threshold"],
        )

        best_key = (
            best_result["absolute_error_difference"],
            best_result["eer_estimate"],
            best_result["threshold"],
        )

        if current_key < best_key:
            best_result = result

    return best_result


def calibrate_pipeline(
    pair_csv: str | Path,
    dataset_root: str | Path,
    pipeline_id: str,
) -> dict[str, Any]:
    """
    Extract development embeddings and calibrate one pipeline.

    Each unique image is processed only once per pipeline.
    Processing failures stop calibration rather than silently
    excluding difficult images.
    """

    config = get_pipeline_config(pipeline_id)
    normalised_pipeline_id = pipeline_id.strip().upper()

    pairs = load_development_pairs(pair_csv)

    embedding_cache = {}

    genuine_distances = []
    impostor_distances = []

    for index, pair in enumerate(pairs, start=1):

        reference_path = resolve_image_path(
            dataset_root,
            pair["ReferenceImage"],
        )

        probe_path = resolve_image_path(
            dataset_root,
            pair["ProbeImage"],
        )

        for image_path in (reference_path, probe_path):

            cache_key = str(image_path)

            if cache_key not in embedding_cache:

                try:
                    extraction = extract_embedding(
                        image_path=image_path,
                        pipeline_id=normalised_pipeline_id,
                    )

                except Exception as exc:
                    raise RuntimeError(
                        f"Embedding extraction failed for pipeline "
                        f"{normalised_pipeline_id}, pair "
                        f"{pair['PairID']}, image {image_path}."
                    ) from exc

                embedding_cache[cache_key] = extraction["embedding"]

        distance = cosine_distance(
            embedding_cache[str(reference_path)],
            embedding_cache[str(probe_path)],
        )

        if pair["ComparisonType"] == "Genuine":
            genuine_distances.append(distance)
        else:
            impostor_distances.append(distance)

        if index % 1000 == 0:
            print(
                f"Pipeline {normalised_pipeline_id}: "
                f"{index}/{len(pairs)} comparisons processed."
            )

    calibration = select_eer_threshold(
        genuine_distances=genuine_distances,
        impostor_distances=impostor_distances,
    )

    return {
        "pipeline_id": normalised_pipeline_id,
        "pipeline_name": config["name"],
        "distance_metric": "cosine",
        "selection_method": "Closest empirical FAR-FRR operating point",
        "threshold": calibration["threshold"],
        "far": calibration["far"],
        "frr": calibration["frr"],
        "eer_estimate": calibration["eer_estimate"],
        "absolute_error_difference":
            calibration["absolute_error_difference"],
        "genuine_comparisons": len(genuine_distances),
        "impostor_comparisons": len(impostor_distances),
        "total_comparisons": len(pairs),
        "unique_images_processed": len(embedding_cache),
    }
