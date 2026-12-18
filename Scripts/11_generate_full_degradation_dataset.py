"""
Preparation 5 - Full Image Degradation Dataset Generator

Purpose:
    Generate all 18 approved degradation conditions for every unique
    Development and Test probe image.

Safety and reproducibility:
    - Original LFW images are never modified.
    - Enrolment/reference images are never degraded.
    - Only unique probe images listed in the comparison-pair CSV are used.
    - Development and Test remain separate.
    - Every condition is generated from the clean original, except the
      three combined conditions, which use the approved fixed sequence.
    - Parameters and deterministic noise seeds match the approved pilot.
    - Output is written to a separate full_output directory.
    - A manifest row is recorded before each output is written. This makes
      interrupted runs resumable without silently overwriting unrelated files.
    - Existing output files not recorded in the manifest cause a safe stop.
"""

from pathlib import Path, PureWindowsPath
import csv
import hashlib
import os
import sys

import cv2
import numpy as np


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = Path(
    r"D:\Study\Applied Research Project\Final Project\lfw"
)

PAIR_FILE = (
    PROJECT_ROOT
    / "methodology_preparation"
    / "03_dataset_split"
    / "12_all_comparison_pairs.csv"
)

IDENTITY_SPLIT_FILE = (
    PROJECT_ROOT
    / "methodology_preparation"
    / "03_dataset_split"
    / "03_identity_split_manifest.csv"
)

IMAGE_SELECTION_FILE = (
    PROJECT_ROOT
    / "methodology_preparation"
    / "03_dataset_split"
    / "08_image_selection_manifest.csv"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "methodology_preparation"
    / "05_image_degradation"
    / "full_output"
)

MANIFEST_FILE = OUTPUT_ROOT / "full_manifest.csv"
SUMMARY_FILE = OUTPUT_ROOT / "generation_summary.txt"


# ---------------------------------------------------------
# 2. FROZEN SETTINGS - MUST MATCH THE APPROVED PILOT
# ---------------------------------------------------------

RANDOM_SEED = 20261118
EXPECTED_IMAGE_SIZE = (250, 250)

EXPECTED_COUNTS = {
    "Development": 2678,
    "Test": 6274,
}

SEVERITY_SETTINGS = {
    "brightness": {
        "mild": 0.8,
        "moderate": 0.6,
        "severe": 0.4,
    },
    "resolution": {
        "mild": 0.75,
        "moderate": 0.50,
        "severe": 0.25,
    },
    "blur": {
        "mild": 0.5,
        "moderate": 1.0,
        "severe": 1.5,
    },
    "jpeg": {
        "mild": 70,
        "moderate": 40,
        "severe": 20,
    },
    "noise": {
        "mild": 5,
        "moderate": 10,
        "severe": 20,
    },
}

DEGRADATIONS = [
    "brightness",
    "resolution",
    "blur",
    "jpeg",
    "noise",
]

SEVERITIES = ["mild", "moderate", "severe"]

CONDITIONS = [
    f"{degradation}_{severity}"
    for degradation in DEGRADATIONS
    for severity in SEVERITIES
] + [
    f"combined_{severity}"
    for severity in SEVERITIES
]

MANIFEST_FIELDS = [
    "Split",
    "ProbeImage",
    "Condition",
    "Severity",
    "Parameters",
    "OutputPath",
    "Width",
    "Height",
]


# ---------------------------------------------------------
# 3. REPRODUCIBLE RANDOM SEED
# ---------------------------------------------------------

def get_noise_seed(relative_path, condition):
    """Match the stable SHA-256 seed calculation used by the pilot."""

    text = f"{RANDOM_SEED}|{relative_path}|{condition}"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return int(digest[:8], 16)


# ---------------------------------------------------------
# 4. INDIVIDUAL DEGRADATION FUNCTIONS
# ---------------------------------------------------------

def apply_brightness(image, multiplier):
    result = image.astype(np.float32) * multiplier
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_resolution(image, scale):
    height, width = image.shape[:2]

    small_width = max(1, round(width * scale))
    small_height = max(1, round(height * scale))

    reduced = cv2.resize(
        image,
        (small_width, small_height),
        interpolation=cv2.INTER_AREA,
    )

    return cv2.resize(
        reduced,
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )


def apply_blur(image, sigma):
    return cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
    )


def apply_jpeg_compression(image, quality):
    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, int(quality)],
    )

    if not success:
        raise RuntimeError("JPEG encoding failed.")

    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    if decoded is None:
        raise RuntimeError("JPEG decoding failed.")

    return decoded


def apply_noise(image, sigma, seed):
    rng = np.random.default_rng(seed)

    noise = rng.normal(
        loc=0.0,
        scale=sigma,
        size=image.shape,
    )

    result = image.astype(np.float32) + noise
    return np.clip(result, 0, 255).astype(np.uint8)


# ---------------------------------------------------------
# 5. GENERATE ONE CONDITION
# ---------------------------------------------------------

def generate_condition(image, degradation, severity,
                       relative_path, condition_name):

    if degradation == "brightness":
        value = SEVERITY_SETTINGS["brightness"][severity]
        result = apply_brightness(image, value)
        parameters = f"brightness_multiplier={value}"

    elif degradation == "resolution":
        value = SEVERITY_SETTINGS["resolution"][severity]
        result = apply_resolution(image, value)
        parameters = f"resolution_scale={value}"

    elif degradation == "blur":
        value = SEVERITY_SETTINGS["blur"][severity]
        result = apply_blur(image, value)
        parameters = f"gaussian_sigma={value}"

    elif degradation == "jpeg":
        value = SEVERITY_SETTINGS["jpeg"][severity]
        result = apply_jpeg_compression(image, value)
        parameters = f"jpeg_quality={value}"

    elif degradation == "noise":
        value = SEVERITY_SETTINGS["noise"][severity]
        seed = get_noise_seed(relative_path, condition_name)
        result = apply_noise(image, value, seed)
        parameters = f"noise_sigma={value};seed={seed}"

    else:
        raise ValueError(f"Unknown degradation: {degradation}")

    return result, parameters


# ---------------------------------------------------------
# 6. GENERATE COMBINED CONDITION
# ---------------------------------------------------------

def generate_combined(image, severity, relative_path):

    result = image.copy()
    parameters = []

    # Fixed order matching the approved pilot:
    # brightness -> resolution -> blur -> noise -> JPEG

    brightness = SEVERITY_SETTINGS["brightness"][severity]
    result = apply_brightness(result, brightness)
    parameters.append(f"brightness={brightness}")

    resolution = SEVERITY_SETTINGS["resolution"][severity]
    result = apply_resolution(result, resolution)
    parameters.append(f"resolution={resolution}")

    blur = SEVERITY_SETTINGS["blur"][severity]
    result = apply_blur(result, blur)
    parameters.append(f"blur_sigma={blur}")

    noise = SEVERITY_SETTINGS["noise"][severity]
    condition_name = f"combined_{severity}"
    seed = get_noise_seed(relative_path, condition_name)
    result = apply_noise(result, noise, seed)
    parameters.append(f"noise_sigma={noise};seed={seed}")

    jpeg = SEVERITY_SETTINGS["jpeg"][severity]
    result = apply_jpeg_compression(result, jpeg)
    parameters.append(f"jpeg_quality={jpeg}")

    return result, ";".join(parameters)



# ---------------------------------------------------------
# 7. VALIDATE INPUT IDENTITIES, IMAGE PATHS AND PAIR FILE
# ---------------------------------------------------------

def safe_relative_parts(relative_path):
    """Reject unsafe paths and require an LFW identity/image path."""

    if not relative_path or "\x00" in relative_path:
        raise ValueError(f"Invalid image path: {relative_path!r}")

    windows_path = PureWindowsPath(relative_path)

    if (
        windows_path.is_absolute()
        or windows_path.drive
        or Path(relative_path).is_absolute()
    ):
        raise ValueError(f"Image path must be relative: {relative_path}")

    parts = windows_path.parts

    if (
        len(parts) != 2
        or any(part in ("", ".", "..") for part in parts)
        or not parts[1].lower().endswith(".jpg")
    ):
        raise ValueError(
            f"Expected an identity folder and JPEG filename: {relative_path}"
        )

    return parts


def load_identity_splits():
    """Load and validate the authoritative identity split manifest."""

    if not IDENTITY_SPLIT_FILE.is_file():
        raise FileNotFoundError(
            f"Identity split manifest not found: {IDENTITY_SPLIT_FILE}"
        )

    identity_splits = {}

    with IDENTITY_SPLIT_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required = {"Identity", "ImageCount", "Category", "Split"}

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "Identity split manifest must contain: "
                "Identity, ImageCount, Category and Split."
            )

        for row in reader:
            identity = row["Identity"]
            split = row["Split"]

            if not identity:
                raise ValueError("Identity split manifest contains an empty identity.")

            if split not in EXPECTED_COUNTS:
                raise ValueError(
                    f"Unexpected split for identity {identity}: {split}"
                )

            if identity in identity_splits:
                raise ValueError(
                    f"Duplicate identity in split manifest: {identity}"
                )

            identity_splits[identity] = split

    if len(identity_splits) != 5749:
        raise ValueError(
            f"Expected 5,749 identities; found {len(identity_splits):,}."
        )

    split_counts = {
        split: sum(
            assigned_split == split
            for assigned_split in identity_splits.values()
        )
        for split in EXPECTED_COUNTS
    }

    if split_counts != {"Development": 1725, "Test": 4024}:
        raise ValueError(
            f"Unexpected identity split counts: {split_counts}"
        )

    print(
        f"Identity split manifest validated: "
        f"{len(identity_splits):,} identities."
    )

    return identity_splits



def load_enrolment_images(identity_splits):
    """Load and validate the approved enrolment image paths."""

    if not IMAGE_SELECTION_FILE.is_file():
        raise FileNotFoundError(
            f"Image selection manifest not found: {IMAGE_SELECTION_FILE}"
        )

    enrolment_images = set()
    enrolment_identities = set()

    with IMAGE_SELECTION_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required = {"Identity", "Split", "Role", "RelativePath"}

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "Image selection manifest is missing required columns."
            )

        for row in reader:
            if row["Role"] != "Enrolment":
                continue

            identity = row["Identity"]
            split = row["Split"]
            relative_path = row["RelativePath"]

            if not identity or not split or not relative_path:
                raise ValueError(
                    "Enrolment manifest contains an empty required value."
                )

            parts = safe_relative_parts(relative_path)

            if parts[0] != identity:
                raise ValueError(
                    f"Enrolment identity/path mismatch: "
                    f"{identity}, {relative_path}"
                )

            if identity_splits.get(identity) != split:
                raise ValueError(
                    f"Enrolment identity has an incorrect or missing split: "
                    f"{identity}"
                )

            if identity in enrolment_identities:
                raise ValueError(
                    f"Multiple enrolment images found for identity: {identity}"
                )

            enrolment_identities.add(identity)
            enrolment_images.add((identity, split, relative_path))

    if len(enrolment_images) != 1680:
        raise ValueError(
            f"Expected 1,680 enrolment images; "
            f"found {len(enrolment_images):,}."
        )

    if len(enrolment_identities) != 1680:
        raise ValueError(
            f"Expected 1,680 enrolment identities; "
            f"found {len(enrolment_identities):,}."
        )

    print(
        f"Enrolment image manifest validated: "
        f"{len(enrolment_images):,} images across "
        f"{len(enrolment_identities):,} identities."
    )

    return enrolment_images


def load_all_probes():
    """Validate comparison pairs and collect unique probe images."""

    if not PAIR_FILE.is_file():
        raise FileNotFoundError(
            f"Comparison-pair file not found: {PAIR_FILE}"
        )

    identity_splits = load_identity_splits()
    enrolment_images = load_enrolment_images(identity_splits)

    probes = {
        "Development": set(),
        "Test": set(),
    }

    pair_ids = set()
    comparison_counts = {
        "Genuine": 0,
        "Impostor": 0,
    }

    with PAIR_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "PairID",
            "Split",
            "ComparisonType",
            "ReferenceIdentity",
            "ReferenceImage",
            "ProbeIdentity",
            "ProbeImage",
            "ExpectedOutcome",
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "Comparison-pair CSV is missing required columns."
            )

        for row in reader:
            pair_id = row["PairID"]
            split = row["Split"]
            comparison_type = row["ComparisonType"]
            reference_identity = row["ReferenceIdentity"]
            reference_image = row["ReferenceImage"]
            probe_identity = row["ProbeIdentity"]
            probe_image = row["ProbeImage"]
            expected_outcome = row["ExpectedOutcome"]

            if not pair_id or pair_id in pair_ids:
                raise ValueError(
                    f"Empty or duplicate comparison PairID: {pair_id}"
                )

            pair_ids.add(pair_id)

            if split not in probes:
                raise ValueError(
                    f"Unexpected comparison split: {split}"
                )

            if comparison_type not in comparison_counts:
                raise ValueError(
                    f"Unexpected comparison type: {comparison_type}"
                )

            if not all([
                reference_identity,
                reference_image,
                probe_identity,
                probe_image,
            ]):
                raise ValueError(
                    f"Missing identity or image path in pair {pair_id}."
                )

            reference_parts = safe_relative_parts(reference_image)
            probe_parts = safe_relative_parts(probe_image)

            if reference_parts[0] != reference_identity:
                raise ValueError(
                    f"Reference identity/path mismatch in pair {pair_id}."
                )

            if probe_parts[0] != probe_identity:
                raise ValueError(
                    f"Probe identity/path mismatch in pair {pair_id}."
                )

            if identity_splits.get(reference_identity) != split:
                raise ValueError(
                    f"Reference identity has an incorrect or missing split "
                    f"in pair {pair_id}: {reference_identity}"
                )

            if identity_splits.get(probe_identity) != split:
                raise ValueError(
                    f"Probe identity has an incorrect or missing split "
                    f"in pair {pair_id}: {probe_identity}"
                )

            if (
                reference_identity,
                split,
                reference_image,
            ) not in enrolment_images:
                raise ValueError(
                    f"Reference image is not an approved enrolment image "
                    f"in pair {pair_id}: {reference_image}"
                )

            if comparison_type == "Genuine":
                if reference_identity != probe_identity:
                    raise ValueError(
                        f"Genuine pair has different identities: {pair_id}"
                    )

                if expected_outcome != "Accept":
                    raise ValueError(
                        f"Genuine pair has an unexpected outcome: {pair_id}"
                    )

            elif comparison_type == "Impostor":
                if reference_identity == probe_identity:
                    raise ValueError(
                        f"Impostor pair has identical identities: {pair_id}"
                    )

                if expected_outcome != "Reject":
                    raise ValueError(
                        f"Impostor pair has an unexpected outcome: {pair_id}"
                    )

            comparison_counts[comparison_type] += 1
            probes[split].add(probe_image)

    expected_pair_counts = {
        "Genuine": 4883,
        "Impostor": 44760,
    }

    if comparison_counts != expected_pair_counts:
        raise ValueError(
            f"Unexpected comparison counts: {comparison_counts}"
        )

    for split, expected_count in EXPECTED_COUNTS.items():
        actual_count = len(probes[split])

        print(f"{split} unique probes: {actual_count:,}")

        if actual_count != expected_count:
            raise ValueError(
                f"{split} probe count mismatch: expected "
                f"{expected_count:,}, found {actual_count:,}."
            )

    total = sum(len(items) for items in probes.values())

    if total != 8952:
        raise ValueError(
            f"Expected 8,952 unique probes; found {total:,}."
        )

    development_identities = {
        PureWindowsPath(path).parts[0]
        for path in probes["Development"]
    }

    test_identities = {
        PureWindowsPath(path).parts[0]
        for path in probes["Test"]
    }

    overlap = development_identities.intersection(test_identities)

    if overlap:
        raise ValueError(
            f"Identities appear in both probe splits: {sorted(overlap)[:10]}"
        )

    print(f"Validated comparison pairs: {len(pair_ids):,}")
    print(f"Genuine comparisons: {comparison_counts['Genuine']:,}")
    print(f"Impostor comparisons: {comparison_counts['Impostor']:,}")
    print(f"Unique probe images: {total:,}")
    print("Identity-level Development/Test separation validated.")

    return {
        split: sorted(items)
        for split, items in probes.items()
    }

# ---------------------------------------------------------
# 8. BUILD MANIFEST RECORDS
# ---------------------------------------------------------

def build_record(split, relative_path, condition):
    severity = condition.rsplit("_", 1)[1]

    if condition.startswith("combined_"):
        parameters = (
            f"brightness={SEVERITY_SETTINGS['brightness'][severity]};"
            f"resolution={SEVERITY_SETTINGS['resolution'][severity]};"
            f"blur_sigma={SEVERITY_SETTINGS['blur'][severity]};"
            f"noise_sigma={SEVERITY_SETTINGS['noise'][severity]};"
            f"seed={get_noise_seed(relative_path, condition)};"
            f"jpeg_quality={SEVERITY_SETTINGS['jpeg'][severity]}"
        )
    else:
        degradation = condition.rsplit("_", 1)[0]

        if degradation == "brightness":
            parameters = (
                f"brightness_multiplier="
                f"{SEVERITY_SETTINGS['brightness'][severity]}"
            )
        elif degradation == "resolution":
            parameters = (
                f"resolution_scale="
                f"{SEVERITY_SETTINGS['resolution'][severity]}"
            )
        elif degradation == "blur":
            parameters = (
                f"gaussian_sigma={SEVERITY_SETTINGS['blur'][severity]}"
            )
        elif degradation == "jpeg":
            parameters = (
                f"jpeg_quality={SEVERITY_SETTINGS['jpeg'][severity]}"
            )
        elif degradation == "noise":
            parameters = (
                f"noise_sigma={SEVERITY_SETTINGS['noise'][severity]};"
                f"seed={get_noise_seed(relative_path, condition)}"
            )
        else:
            raise ValueError(f"Unknown condition: {condition}")

    output_path = (
        OUTPUT_ROOT
        / split
        / condition
        / Path(*safe_relative_parts(relative_path))
    ).with_suffix(".png")

    return {
        "Split": split,
        "ProbeImage": relative_path,
        "Condition": condition,
        "Severity": severity,
        "Parameters": parameters,
        "OutputPath": output_path.relative_to(PROJECT_ROOT).as_posix(),
        "Width": EXPECTED_IMAGE_SIZE[0],
        "Height": EXPECTED_IMAGE_SIZE[1],
    }


def record_key(record):
    return (
        record["Split"],
        record["ProbeImage"],
        record["Condition"],
    )


# ---------------------------------------------------------
# 9. MANIFEST AND EXISTING OUTPUT VALIDATION
# ---------------------------------------------------------

def load_existing_manifest():
    if not MANIFEST_FILE.exists():
        return set()

    completed_or_scheduled = set()

    with MANIFEST_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != MANIFEST_FIELDS:
            raise ValueError(
                "Existing manifest has an unexpected structure. "
                "Do not edit it manually; inspect it before continuing."
            )

        for row in reader:
            key = record_key(row)

            if key in completed_or_scheduled:
                raise ValueError(f"Duplicate manifest record: {key}")

            completed_or_scheduled.add(key)

            if row["Split"] not in EXPECTED_COUNTS:
                raise ValueError(f"Unexpected manifest split: {row['Split']}")

            if row["Condition"] not in CONDITIONS:
                raise ValueError(f"Unexpected manifest condition: {row['Condition']}")

            expected = build_record(*key)

            for field in MANIFEST_FIELDS:
                if row[field] != str(expected[field]):
                    raise ValueError(
                        f"Manifest validation failed for {key}, field {field}. "
                        "Do not continue until this is investigated."
                    )

    return completed_or_scheduled


def check_for_untracked_output_files(manifest_keys):
    """Stop rather than overwrite files not accounted for by the manifest."""

    if not OUTPUT_ROOT.exists():
        return

    tracked_paths = set()

    for split, relative_path, condition in manifest_keys:
        record = build_record(split, relative_path, condition)
        tracked_paths.add(record["OutputPath"].replace("/", os.sep).lower())

    for path in OUTPUT_ROOT.rglob("*.png"):
        if path.name.endswith(".tmp.png"):
            continue

        relative = path.relative_to(PROJECT_ROOT).as_posix().replace("/", os.sep).lower()

        if relative not in tracked_paths:
            raise FileExistsError(
                "Found a PNG output that is not recorded in the manifest:\n"
                f"{path}\n"
                "No files have been overwritten. Inspect this file and the "
                "full_output folder before continuing."
            )


def initialise_manifest():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    if not MANIFEST_FILE.exists():
        with MANIFEST_FILE.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            file.flush()


# ---------------------------------------------------------
# 10. GENERATE OR RESUME ONE IMAGE
# ---------------------------------------------------------

def generate_image_for_record(record, original):
    condition = record["Condition"]
    severity = record["Severity"]
    relative_path = record["ProbeImage"]

    if condition.startswith("combined_"):
        degraded, parameters = generate_combined(
            original,
            severity,
            relative_path,
        )
    else:
        degradation = condition.rsplit("_", 1)[0]
        degraded, parameters = generate_condition(
            original,
            degradation,
            severity,
            relative_path,
            condition,
        )

    if parameters != record["Parameters"]:
        raise RuntimeError(
            f"Parameter mismatch while generating {relative_path}, {condition}."
        )

    output_path = PROJECT_ROOT / Path(record["OutputPath"])

    if (degraded.shape[1], degraded.shape[0]) != EXPECTED_IMAGE_SIZE:
        raise RuntimeError(
            f"Generated image has unexpected dimensions: {output_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temporary PNG in the same directory, then atomically replace.
    # If interrupted before replacement, the final file remains absent and
    # the next run safely regenerates it.
    temporary_path = output_path.with_name(
        output_path.stem + ".tmp.png"
    )

    if temporary_path.exists():
        temporary_path.unlink()

    if not cv2.imwrite(str(temporary_path), degraded):
        raise RuntimeError(f"Could not write temporary image: {temporary_path}")

    os.replace(temporary_path, output_path)


def existing_output_is_valid(record):
    output_path = PROJECT_ROOT / Path(record["OutputPath"])

    if not output_path.is_file():
        return False

    image = cv2.imread(str(output_path), cv2.IMREAD_COLOR)

    if image is None:
        return False

    return (
        image.shape[1] == EXPECTED_IMAGE_SIZE[0]
        and image.shape[0] == EXPECTED_IMAGE_SIZE[1]
    )


# ---------------------------------------------------------
# 11. WRITE SUMMARY
# ---------------------------------------------------------

def write_summary(manifest_count, generated_now, resumed_existing, errors):
    expected_total = (
        sum(EXPECTED_COUNTS.values()) * len(CONDITIONS)
    )

    lines = [
        "FULL IMAGE DEGRADATION GENERATION SUMMARY",
        "=========================================",
        "",
        f"Random seed: {RANDOM_SEED}",
        f"Development unique probes: {EXPECTED_COUNTS['Development']:,}",
        f"Test unique probes: {EXPECTED_COUNTS['Test']:,}",
        f"Conditions per probe: {len(CONDITIONS)}",
        f"Expected degraded images: {expected_total:,}",
        f"Manifest records: {manifest_count:,}",
        f"Images generated during this run: {generated_now:,}",
        f"Existing valid images resumed/skipped: {resumed_existing:,}",
        f"Errors: {errors:,}",
        "",
        "Degradation parameters are frozen to the approved pilot settings.",
        "Combined order: brightness -> resolution -> blur -> noise -> JPEG.",
        "Original images and enrolment/reference images were not modified.",
        "",
    ]

    if manifest_count == expected_total and errors == 0:
        lines.append("Status: GENERATION COMPLETE - run final validation.")
    else:
        lines.append("Status: INCOMPLETE - rerun this script to resume safely.")

    SUMMARY_FILE.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------
# 12. MAIN
# ---------------------------------------------------------

def main():
    print("\nFULL IMAGE DEGRADATION GENERATION")
    print("=================================")
    print(f"Project: {PROJECT_ROOT}")
    print(f"Dataset: {DATASET_ROOT}")
    print(f"Output: {OUTPUT_ROOT}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Conditions: {len(CONDITIONS)}")
    print(f"Expected total: {8952 * len(CONDITIONS):,}")

    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_ROOT}")

    if not PAIR_FILE.is_file():
        raise FileNotFoundError(f"Comparison-pair file not found: {PAIR_FILE}")

    probes = load_all_probes()

    # Validate that every referenced source file exists before creating output.
    print("\nChecking source image paths...")
    for split, paths in probes.items():
        for relative_path in paths:
            source_path = DATASET_ROOT / Path(*safe_relative_parts(relative_path))
            if not source_path.is_file():
                raise FileNotFoundError(f"Probe image not found: {source_path}")

    print("All 8,952 source image paths exist.")

    initialise_manifest()
    manifest_keys = load_existing_manifest()
    check_for_untracked_output_files(manifest_keys)

    expected_total = 8952 * len(CONDITIONS)
    if len(manifest_keys) > expected_total:
        raise ValueError("Manifest contains more records than expected.")

    generated_now = 0
    resumed_existing = 0
    errors = 0
    manifest_count = len(manifest_keys)

    # Append each record to the manifest BEFORE writing its image.
    # Therefore, after interruption, a missing output can be regenerated.
    with MANIFEST_FILE.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as manifest_file:

        writer = csv.DictWriter(
            manifest_file,
            fieldnames=MANIFEST_FIELDS,
        )

        processed_probes = 0

        for split in ("Development", "Test"):
            for relative_path in probes[split]:
                source_path = (
                    DATASET_ROOT
                    / Path(*safe_relative_parts(relative_path))
                )

                original = cv2.imread(
                    str(source_path),
                    cv2.IMREAD_COLOR,
                )

                if original is None:
                    raise RuntimeError(f"Could not read source image: {source_path}")

                if (
                    original.shape[1],
                    original.shape[0],
                ) != EXPECTED_IMAGE_SIZE:
                    raise ValueError(
                        f"Unexpected source dimensions for {source_path}: "
                        f"{original.shape[1]}x{original.shape[0]}"
                    )

                for condition in CONDITIONS:
                    record = build_record(split, relative_path, condition)
                    key = record_key(record)
                    output_path = PROJECT_ROOT / Path(record["OutputPath"])

                    if key not in manifest_keys:
                        writer.writerow(record)
                        manifest_file.flush()
                        manifest_keys.add(key)
                        manifest_count += 1

                    if existing_output_is_valid(record):
                        resumed_existing += 1
                        continue

                    # Remove an invalid/truncated output only when its path is
                    # already accounted for by this generator's manifest.
                    if output_path.exists():
                        output_path.unlink()

                    generate_image_for_record(record, original)
                    generated_now += 1

                processed_probes += 1

                if processed_probes % 50 == 0:
                    print(
                        f"Progress: {processed_probes:,}/8,952 probes | "
                        f"manifest records: {manifest_count:,}/{expected_total:,} | "
                        f"generated this run: {generated_now:,}"
                    )

    print("\nGENERATION LOOP FINISHED")
    print("========================")
    print(f"Manifest records: {manifest_count:,}")
    print(f"Generated during this run: {generated_now:,}")
    print(f"Existing valid outputs skipped: {resumed_existing:,}")
    print(f"Expected images: {expected_total:,}")

    write_summary(
        manifest_count,
        generated_now,
        resumed_existing,
        errors,
    )

    if manifest_count != expected_total:
        raise RuntimeError(
            f"Manifest has {manifest_count:,} records; "
            f"expected {expected_total:,}."
        )

    print(f"Manifest: {MANIFEST_FILE}")
    print(f"Summary: {SUMMARY_FILE}")
    print("\nNext step: run the separate full-output validation checks.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nERROR")
        print("=====")
        print(error)
        print(
            "\nThe script stops rather than silently overwriting unrelated files. "
            "Inspect the message above before rerunning."
        )
        sys.exit(1)
