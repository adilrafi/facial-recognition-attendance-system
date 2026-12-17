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
import argparse
import csv
import hashlib
import os
import sys

import cv2
import numpy as np


# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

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
    enrolment_paths = {item[2] for item in enrolment_images}

    probes = {
        "Development": set(),
        "Test": set(),
    }

    pair_ids = set()
    comparison_counts = {
        "Genuine": 0,
        "Impostor": 0,
    }
    impostor_counts_by_probe = {}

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

            if probe_image in enrolment_paths:
                raise ValueError(
                    f"Probe image is also an approved enrolment image "
                    f"in pair {pair_id}: {probe_image}"
                )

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

                probe_key = (split, probe_image)
                impostor_counts_by_probe[probe_key] = (
                    impostor_counts_by_probe.get(probe_key, 0) + 1
                )

            comparison_counts[comparison_type] += 1
            probes[split].add(probe_image)

    # The approved comparison design assigns five impostor references to
    # every unique probe. Validate this per probe, not only in aggregate.
    for split, split_probes in probes.items():
        for probe_image in split_probes:
            count = impostor_counts_by_probe.get((split, probe_image), 0)
            if count != 5:
                raise ValueError(
                    f"Expected exactly five impostor comparisons for probe "
                    f"{split}/{probe_image}; found {count}."
                )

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
                f"resolution_scale={SEVERITY_SETTINGS['resolution'][severity]}"
            )
        elif degradation == "blur":
            parameters = f"gaussian_sigma={SEVERITY_SETTINGS['blur'][severity]}"
        elif degradation == "jpeg":
            parameters = f"jpeg_quality={SEVERITY_SETTINGS['jpeg'][severity]}"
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


CHECKSUM_FILE = OUTPUT_ROOT / "full_checksums.csv"

CHECKSUM_FIELDS = [
    "Split",
    "ProbeImage",
    "Condition",
    "OutputPath",
    "SHA256",
]

EXPECTED_PROBE_TOTAL = sum(EXPECTED_COUNTS.values())
EXPECTED_IMAGE_TOTAL = EXPECTED_PROBE_TOTAL * len(CONDITIONS)


def expected_manifest_keys(probes):
    return {
        (split, relative_path, condition)
        for split in ("Development", "Test")
        for relative_path in probes[split]
        for condition in CONDITIONS
    }


# ---------------------------------------------------------
# 9. READ-ONLY PREFLIGHT OF EXISTING OUTPUT
# ---------------------------------------------------------

def load_existing_manifest(expected_keys):
    """Read the manifest and reject stale, foreign or malformed records."""

    if not MANIFEST_FILE.exists():
        return set()

    completed_or_scheduled = set()

    with MANIFEST_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != MANIFEST_FIELDS:
            raise ValueError(
                "Existing manifest has an unexpected structure. "
                "No output files have been changed."
            )

        for row in reader:
            key = record_key(row)

            if key in completed_or_scheduled:
                raise ValueError(f"Duplicate manifest record: {key}")

            if key not in expected_keys:
                raise ValueError(
                    f"Manifest contains a record outside the approved "
                    f"current probe set: {key}"
                )

            expected = build_record(*key)

            for field in MANIFEST_FIELDS:
                if row[field] != str(expected[field]):
                    raise ValueError(
                        f"Manifest validation failed for {key}, field "
                        f"{field}. No output files have been changed."
                    )

            completed_or_scheduled.add(key)

    return completed_or_scheduled


def load_existing_checksums(manifest_keys):
    """Read and validate the SHA-256 ledger."""

    if not CHECKSUM_FILE.exists():
        return {}

    checksums = {}

    with CHECKSUM_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != CHECKSUM_FIELDS:
            raise ValueError(
                "Existing checksum ledger has an unexpected structure. "
                "No output files have been changed."
            )

        for row in reader:
            key = (row["Split"], row["ProbeImage"], row["Condition"])

            if key in checksums:
                raise ValueError(f"Duplicate checksum record: {key}")

            if key not in manifest_keys:
                raise ValueError(
                    f"Checksum record has no matching manifest record: {key}"
                )

            expected = build_record(*key)

            if row["OutputPath"] != expected["OutputPath"]:
                raise ValueError(
                    f"Checksum output path mismatch for {key}"
                )

            digest = row["SHA256"].lower()

            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ValueError(f"Invalid SHA-256 value for {key}")

            checksums[key] = digest

    return checksums


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def inspect_existing_output_files(manifest_keys, checksum_map):
    """
    Inspect every existing file before writing anything.

    Only the two ledgers, the summary, and PNG files explicitly listed in
    the manifest are permitted. Temporary files and all other file types
    cause a safe stop.
    """

    if not OUTPUT_ROOT.exists():
        return

    allowed_metadata = {
        MANIFEST_FILE.resolve(),
        CHECKSUM_FILE.resolve(),
        SUMMARY_FILE.resolve(),
    }

    expected_output_paths = {
        (PROJECT_ROOT / Path(build_record(*key)["OutputPath"])).resolve(): key
        for key in manifest_keys
    }

    for path in OUTPUT_ROOT.rglob("*"):
        if not path.is_file():
            continue

        resolved = path.resolve()

        if resolved in allowed_metadata:
            continue

        key = expected_output_paths.get(resolved)

        if key is None:
            raise FileExistsError(
                "Unexpected file found inside full_output:\n"
                f"{path}\n"
                "No files have been changed. Inspect the folder before "
                "continuing. Temporary files are also treated as unexpected."
            )

        if key not in checksum_map:
            raise ValueError(
                "An output image exists but has no checksum record:\n"
                f"{path}\n"
                "The script will not trust or overwrite this file."
            )

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError(f"Existing output image cannot be decoded: {path}")

        if (
            image.shape[1] != EXPECTED_IMAGE_SIZE[0]
            or image.shape[0] != EXPECTED_IMAGE_SIZE[1]
        ):
            raise ValueError(
                f"Existing output image has incorrect dimensions: {path}"
            )

        actual_digest = sha256_file(path)

        if actual_digest != checksum_map[key]:
            raise ValueError(
                f"Existing output image checksum mismatch: {path}\n"
                "The script will not overwrite this file."
            )


# ---------------------------------------------------------
# 10. SOURCE IMAGE PREFLIGHT
# ---------------------------------------------------------

def validate_all_source_images(probes):
    """
    Decode every source image before creating or modifying full_output.

    Images are checked one at a time to avoid loading the full dataset
    into memory.
    """

    total = 0

    print("\nPreflighting all source images...")
    for split in ("Development", "Test"):
        for relative_path in probes[split]:
            source_path = (
                DATASET_ROOT / Path(*safe_relative_parts(relative_path))
            )

            if not source_path.is_file():
                raise FileNotFoundError(
                    f"Probe source image not found: {source_path}"
                )

            image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)

            if image is None:
                raise ValueError(
                    f"Probe source image cannot be decoded: {source_path}"
                )

            if (
                image.shape[1] != EXPECTED_IMAGE_SIZE[0]
                or image.shape[0] != EXPECTED_IMAGE_SIZE[1]
            ):
                raise ValueError(
                    f"Unexpected source dimensions for {source_path}: "
                    f"{image.shape[1]}x{image.shape[0]}"
                )

            total += 1

    if total != EXPECTED_PROBE_TOTAL:
        raise ValueError(
            f"Source preflight checked {total:,} images; "
            f"expected {EXPECTED_PROBE_TOTAL:,}."
        )

    print(f"Source preflight passed: {total:,} readable 250x250 images.")


# ---------------------------------------------------------
# 11. INITIALISE LEDGERS AFTER PREFLIGHT
# ---------------------------------------------------------

def initialise_ledgers():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    if not MANIFEST_FILE.exists():
        with MANIFEST_FILE.open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            file.flush()
            os.fsync(file.fileno())

    if not CHECKSUM_FILE.exists():
        with CHECKSUM_FILE.open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=CHECKSUM_FIELDS)
            writer.writeheader()
            file.flush()
            os.fsync(file.fileno())


def append_manifest_record(writer, file_handle, record):
    writer.writerow(record)
    file_handle.flush()
    os.fsync(file_handle.fileno())


def append_checksum_record(writer, file_handle, record, digest):
    writer.writerow({
        "Split": record["Split"],
        "ProbeImage": record["ProbeImage"],
        "Condition": record["Condition"],
        "OutputPath": record["OutputPath"],
        "SHA256": digest,
    })
    file_handle.flush()
    os.fsync(file_handle.fileno())


# ---------------------------------------------------------
# 12. GENERATE OR RESUME ONE IMAGE
# ---------------------------------------------------------

def create_degraded_image(record, original):
    condition = record["Condition"]
    severity = record["Severity"]
    relative_path = record["ProbeImage"]

    if condition.startswith("combined_"):
        degraded, parameters = generate_combined(
            original, severity, relative_path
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
            f"Parameter mismatch for {relative_path}, {condition}."
        )

    if (
        degraded.shape[1] != EXPECTED_IMAGE_SIZE[0]
        or degraded.shape[0] != EXPECTED_IMAGE_SIZE[1]
    ):
        raise RuntimeError(
            f"Generated image has unexpected dimensions for "
            f"{relative_path}, {condition}."
        )

    return degraded


def generate_image_for_record(
    record,
    original,
    checksum_map,
    checksum_writer,
    checksum_file,
):
    output_path = PROJECT_ROOT / Path(record["OutputPath"])
    key = record_key(record)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    degraded = create_degraded_image(record, original)

    # Temporary file is in the same directory so os.replace is atomic
    # on the same filesystem.
    temporary_path = output_path.with_name(output_path.stem + ".tmp.png")

    if temporary_path.exists():
        raise FileExistsError(
            f"Temporary output already exists; inspect it manually: "
            f"{temporary_path}"
        )

    if not cv2.imwrite(str(temporary_path), degraded):
        raise RuntimeError(
            f"Could not write temporary image: {temporary_path}"
        )

    check = cv2.imread(str(temporary_path), cv2.IMREAD_COLOR)

    if check is None or (
        check.shape[1] != EXPECTED_IMAGE_SIZE[0]
        or check.shape[0] != EXPECTED_IMAGE_SIZE[1]
    ):
        raise RuntimeError(
            f"Temporary output failed image validation: {temporary_path}"
        )

    digest = sha256_file(temporary_path)

    # If a checksum was recorded before an interruption, deterministic
    # regeneration must reproduce the same bytes.
    previous_digest = checksum_map.get(key)

    if previous_digest is not None and digest != previous_digest:
        raise RuntimeError(
            f"Regenerated output checksum differs from the existing "
            f"ledger for {key}. The final image was not replaced."
        )

    # Record the expected digest before replacing the final image.
    # If interrupted after this point, the next run can regenerate the
    # missing image and verify it against the already-recorded digest.
    if previous_digest is None:
        append_checksum_record(
            checksum_writer, checksum_file, record, digest
        )
        checksum_map[key] = digest

    os.replace(temporary_path, output_path)

    # If generation fails, any temporary file remains visible. The next
    # run will stop during preflight so it can be inspected manually.


def existing_output_is_valid(record, checksum_map):
    output_path = PROJECT_ROOT / Path(record["OutputPath"])
    key = record_key(record)

    if not output_path.is_file():
        return False

    if key not in checksum_map:
        raise ValueError(
            f"Output exists without a checksum record: {output_path}"
        )

    image = cv2.imread(str(output_path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Existing output cannot be decoded: {output_path}")

    if (
        image.shape[1] != EXPECTED_IMAGE_SIZE[0]
        or image.shape[0] != EXPECTED_IMAGE_SIZE[1]
    ):
        raise ValueError(
            f"Existing output has incorrect dimensions: {output_path}"
        )

    if sha256_file(output_path) != checksum_map[key]:
        raise ValueError(
            f"Existing output checksum mismatch: {output_path}"
        )

    return True


# ---------------------------------------------------------
# 13. INDEPENDENT FINAL VALIDATION
# ---------------------------------------------------------

def final_validation(probes, manifest_keys, checksum_map):
    expected_keys = expected_manifest_keys(probes)

    if manifest_keys != expected_keys:
        missing = expected_keys - manifest_keys
        extra = manifest_keys - expected_keys
        raise RuntimeError(
            "Final manifest key set does not match the approved probe set. "
            f"Missing: {len(missing):,}; extra: {len(extra):,}."
        )

    if len(manifest_keys) != EXPECTED_IMAGE_TOTAL:
        raise RuntimeError(
            f"Final manifest count is {len(manifest_keys):,}; "
            f"expected {EXPECTED_IMAGE_TOTAL:,}."
        )

    if set(checksum_map) != expected_keys:
        missing = expected_keys - set(checksum_map)
        extra = set(checksum_map) - expected_keys
        raise RuntimeError(
            "Final checksum key set is incomplete. "
            f"Missing: {len(missing):,}; extra: {len(extra):,}."
        )

    print("\nRunning independent final output validation...")
    checked = 0

    for key in sorted(expected_keys):
        record = build_record(*key)
        output_path = PROJECT_ROOT / Path(record["OutputPath"])

        if not output_path.is_file():
            raise FileNotFoundError(
                f"Final output is missing: {output_path}"
            )

        image = cv2.imread(str(output_path), cv2.IMREAD_COLOR)

        if image is None:
            raise RuntimeError(
                f"Final output cannot be decoded: {output_path}"
            )

        if (
            image.shape[1] != EXPECTED_IMAGE_SIZE[0]
            or image.shape[0] != EXPECTED_IMAGE_SIZE[1]
        ):
            raise RuntimeError(
                f"Final output dimensions are incorrect: {output_path}"
            )

        if sha256_file(output_path) != checksum_map[key]:
            raise RuntimeError(
                f"Final output checksum mismatch: {output_path}"
            )

        checked += 1

        if checked % 10000 == 0:
            print(
                f"Final verification: {checked:,}/"
                f"{EXPECTED_IMAGE_TOTAL:,} images"
            )

    if checked != EXPECTED_IMAGE_TOTAL:
        raise RuntimeError(
            f"Final verification checked {checked:,} images; "
            f"expected {EXPECTED_IMAGE_TOTAL:,}."
        )

    # Re-scan after generation. This catches unexpected files and leftovers.
    inspect_existing_output_files(manifest_keys, checksum_map)

    print(
        f"FINAL VALIDATION PASSED: {checked:,} images, "
        "all dimensions and SHA-256 checksums verified."
    )


# ---------------------------------------------------------
# 14. GENERATION STATUS AND COMPLETION SUMMARY
# ---------------------------------------------------------

def write_in_progress_summary():
    lines = [
        "FULL IMAGE DEGRADATION GENERATION SUMMARY",
        "=========================================",
        "",
        f"Random seed: {RANDOM_SEED}",
        f"Expected degraded images: {EXPECTED_IMAGE_TOTAL:,}",
        "Status: IN PROGRESS - final validation has not yet passed.",
    ]
    SUMMARY_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary(generated_now, resumed_existing):
    lines = [
        "FULL IMAGE DEGRADATION GENERATION SUMMARY",
        "=========================================",
        "",
        f"Random seed: {RANDOM_SEED}",
        f"Development unique probes: {EXPECTED_COUNTS['Development']:,}",
        f"Test unique probes: {EXPECTED_COUNTS['Test']:,}",
        f"Conditions per probe: {len(CONDITIONS)}",
        f"Expected degraded images: {EXPECTED_IMAGE_TOTAL:,}",
        f"Manifest records: {EXPECTED_IMAGE_TOTAL:,}",
        f"Checksum records: {EXPECTED_IMAGE_TOTAL:,}",
        f"Images generated during this run: {generated_now:,}",
        f"Existing verified images resumed/skipped: {resumed_existing:,}",
        "",
        "Final validation: PASSED",
        "All output images are readable, 250x250, and SHA-256 verified.",
        "Degradation parameters are frozen to the approved pilot settings.",
        "Combined order: brightness -> resolution -> blur -> noise -> JPEG.",
        "Original images and enrolment/reference images were not modified.",
        "",
        "Status: GENERATION COMPLETE",
    ]

    SUMMARY_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------
# 15. MAIN
# ---------------------------------------------------------

def main(validate_only=False):
    print("\nFULL IMAGE DEGRADATION GENERATION")
    print("=================================")
    print(f"Project: {PROJECT_ROOT}")
    print(f"Dataset: {DATASET_ROOT}")
    print(f"Output: {OUTPUT_ROOT}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Conditions: {len(CONDITIONS)}")
    print(f"Expected probes: {EXPECTED_PROBE_TOTAL:,}")
    print(f"Expected output images: {EXPECTED_IMAGE_TOTAL:,}")

    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_ROOT}"
        )

    # Stage 1: validate all authoritative inputs.
    probes = load_all_probes()
    expected_keys = expected_manifest_keys(probes)

    if len(expected_keys) != EXPECTED_IMAGE_TOTAL:
        raise RuntimeError(
            f"Expected {EXPECTED_IMAGE_TOTAL:,} unique output keys; "
            f"built {len(expected_keys):,}."
        )

    # Stage 2: decode every source before touching the output directory.
    validate_all_source_images(probes)

    # Stage 3: read-only inspection of all existing output state.
    manifest_keys = load_existing_manifest(expected_keys)
    checksum_map = load_existing_checksums(manifest_keys)
    inspect_existing_output_files(manifest_keys, checksum_map)

    print("\nExisting output preflight passed.")
    print(f"Existing manifest records: {len(manifest_keys):,}")
    print(f"Existing checksum records: {len(checksum_map):,}")

    if validate_only:
        print("\nVALIDATION-ONLY MODE COMPLETE")
        print("============================")
        print("Authoritative CSV inputs: PASSED")
        print(f"Source probe images: {EXPECTED_PROBE_TOTAL:,} readable 250x250 images")
        print(f"Expected degraded images: {EXPECTED_IMAGE_TOTAL:,}")
        print("Existing output state: PASSED")
        print("No output directories, ledgers, summaries or degraded images were created or modified.")
        return

    # Stage 4: only now create missing ledgers/directories.
    initialise_ledgers()
    write_in_progress_summary()

    generated_now = 0
    resumed_existing = 0
    processed_probes = 0

    with (
        MANIFEST_FILE.open("a", newline="", encoding="utf-8") as manifest_file,
        CHECKSUM_FILE.open("a", newline="", encoding="utf-8") as checksum_file,
    ):
        manifest_writer = csv.DictWriter(
            manifest_file, fieldnames=MANIFEST_FIELDS
        )
        checksum_writer = csv.DictWriter(
            checksum_file, fieldnames=CHECKSUM_FIELDS
        )

        for split in ("Development", "Test"):
            for relative_path in probes[split]:
                source_path = (
                    DATASET_ROOT / Path(*safe_relative_parts(relative_path))
                )

                original = cv2.imread(
                    str(source_path), cv2.IMREAD_COLOR
                )

                if original is None:
                    raise RuntimeError(
                        f"Source image became unreadable after preflight: "
                        f"{source_path}"
                    )

                if (
                    original.shape[1] != EXPECTED_IMAGE_SIZE[0]
                    or original.shape[0] != EXPECTED_IMAGE_SIZE[1]
                ):
                    raise RuntimeError(
                        f"Source dimensions changed after preflight: "
                        f"{source_path}"
                    )

                for condition in CONDITIONS:
                    record = build_record(split, relative_path, condition)
                    key = record_key(record)

                    if key not in manifest_keys:
                        append_manifest_record(
                            manifest_writer, manifest_file, record
                        )
                        manifest_keys.add(key)

                    if existing_output_is_valid(record, checksum_map):
                        resumed_existing += 1
                        continue

                    generate_image_for_record(
                        record,
                        original,
                        checksum_map,
                        checksum_writer,
                        checksum_file,
                    )
                    generated_now += 1

                processed_probes += 1

                if processed_probes % 50 == 0:
                    print(
                        f"Generation progress: {processed_probes:,}/"
                        f"{EXPECTED_PROBE_TOTAL:,} probes | "
                        f"manifest: {len(manifest_keys):,}/"
                        f"{EXPECTED_IMAGE_TOTAL:,} | "
                        f"generated this run: {generated_now:,}"
                    )

    # Stage 5: independent verification of every expected output.
    final_validation(probes, manifest_keys, checksum_map)

    # Stage 6: report completion only after every check has passed.
    write_summary(generated_now, resumed_existing)

    print("\nGENERATION AND FINAL VALIDATION COMPLETE")
    print("=========================================")
    print(f"Verified images: {EXPECTED_IMAGE_TOTAL:,}")
    print(f"Generated during this run: {generated_now:,}")
    print(f"Existing verified images skipped: {resumed_existing:,}")
    print(f"Manifest: {MANIFEST_FILE}")
    print(f"Checksums: {CHECKSUM_FILE}")
    print(f"Summary: {SUMMARY_FILE}")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Generate the approved full image degradation dataset. "
            "Use --validate-only to run all input and output preflight checks "
            "without creating or modifying output files."
        )
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate CSV inputs, all source probes and existing output state, then exit without writing.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        arguments = parse_arguments()
        main(validate_only=arguments.validate_only)
    except Exception as error:
        print("\nERROR")
        print("=====")
        print(error)
        print(
            "\nThe script stopped. It does not automatically delete or "
            "overwrite unexpected files. Inspect the error and output folder "
            "before attempting recovery or rerunning."
        )
        sys.exit(1)
