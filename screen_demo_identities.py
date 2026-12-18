
import csv
from pathlib import Path

from src.models.face_pipeline import (
    extract_embedding,
    FacePipelineError,
)


PROJECT_DIR = Path(__file__).resolve().parent

LFW_DIR = Path(
    r"D:\Study\Applied Research Project\Final Project\lfw"
)

IDENTITY_COUNTS_FILE = (
    PROJECT_DIR
    / "methodology_preparation"
    / "03_dataset_split"
    / "01_identity_image_counts.csv"
)

DEVELOPMENT_PAIRS_FILE = (
    PROJECT_DIR
    / "methodology_preparation"
    / "07_threshold_calibration"
    / "local_output"
    / "common_comparison_set"
    / "common_development_pairs.csv"
)

TEST_PAIRS_FILE = (
    PROJECT_DIR
    / "methodology_preparation"
    / "07_threshold_calibration"
    / "local_output"
    / "common_test_comparison_set"
    / "common_test_pairs.csv"
)

REPORT_FILE = (
    PROJECT_DIR
    / "data"
    / "attendance_demo"
    / "candidate_screening_report_round2.csv"
)

ALREADY_SCREENED = {
    "Bill_Paxton",
    "Anibal_Ibarra",
    "Habib_Rizieq",
    "Pupi_Avati",
    "Andrew_Weissmann",
    "Hector_Babenco",
    "James_Cameron",
    "Jose_Sarney",
    "Lino_Oviedo",
    "Makhdoom_Amin_Fahim",
    "Ozzy_Osbourne",
    "Paul_Sarbanes",
    "Paul_Shanley",
    "Rick_Dinse",
    "Robert_Evans",
    "Abdel_Nasser_Assidi",
    "Adolfo_Rodriguez_Saa",
    "Alejandro_Atchugarry",
    "Alison_Lohman",
    "Andrew_Bunner",
    "Andrew_Niccol",
    "Ben_Glisan",
    "Bertrand_Bonello",
    "Betsy_Smith",
    "Bijan_Namdar_Zangeneh",
    "Blythe_Danner",
}

TARGET_IDENTITIES = 5


def load_used_identities():
    """Collect identities used in the final comparison sets."""

    used = set()

    for file_path in (
        DEVELOPMENT_PAIRS_FILE,
        TEST_PAIRS_FILE,
    ):
        with file_path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:
            for row in csv.DictReader(file):
                used.add(row["ReferenceIdentity"])
                used.add(row["ProbeIdentity"])

    return used


def load_candidates(used_identities):
    """Select eligible identities outside the comparison sets."""

    candidates = []

    with IDENTITY_COUNTS_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        for row in csv.DictReader(file):
            identity = row["Identity"]
            image_count = int(row["ImageCount"])

            if image_count < 2:
                continue

            if identity in used_identities:
                continue

            if identity in ALREADY_SCREENED:
                continue

            candidates.append((identity, image_count))

    candidates.sort(key=lambda item: (-item[1], item[0]))

    return candidates


def screen_candidates():
    used_identities = load_used_identities()
    candidates = load_candidates(used_identities)


    print("DEMONSTRATION IDENTITY SCREENING")
    print("=" * 45)
    print(f"Identities in comparison sets: {len(used_identities)}")
    print(f"Eligible candidates: {len(candidates)}")
    print("Pipeline: A (MTCNN + FaceNet512)")
    print()

    selected = []
    report_rows = []

    for identity, expected_count in candidates:

        identity_folder = LFW_DIR / identity
        images = sorted(identity_folder.glob("*.jpg"))

        if not images:
            continue

        print(f"Checking {identity} ({expected_count} images)")

        suitable_images = []

        for image_path in images:
            try:
                result = extract_embedding(
                    image_path=image_path,
                    pipeline_id="A",
                )

                suitable_images.append(image_path)

                report_rows.append({
                    "Identity": identity,
                    "Image": image_path.name,
                    "Status": "ONE_FACE",
                    "Details": (
                        f'{result["embedding_dimensions"]} '
                        "embedding dimensions"
                    ),
                })

                print(f"  PASS: {image_path.name}")

            except FacePipelineError as exc:
                report_rows.append({
                    "Identity": identity,
                    "Image": image_path.name,
                    "Status": "UNSUITABLE",
                    "Details": str(exc),
                })

                print(f"  SKIP: {image_path.name} - {exc}")

        if len(suitable_images) >= 2:
            selected.append({
                "identity": identity,
                "images": suitable_images,
            })

            print(
                f"  SELECTED: {identity} "
                f"({len(suitable_images)} suitable images)"
            )

        if len(selected) == TARGET_IDENTITIES:
            break

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with REPORT_FILE.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Identity",
                "Image",
                "Status",
                "Details",
            ],
        )
        writer.writeheader()
        writer.writerows(report_rows)

    print()
    print("=" * 45)
    print(f"Additional identities selected: {len(selected)}")

    for item in selected:
        print(f"\n{item['identity']}")

        for image_path in item["images"]:
            print(f"  {image_path.name}")

    print()
    print(f"Screening report saved to: {REPORT_FILE}")

    if len(selected) < TARGET_IDENTITIES:
        print(
            "\nOnly some of the required identities were found. "
            "More candidates may need to be screened."
        )


if __name__ == "__main__":
    screen_candidates()
