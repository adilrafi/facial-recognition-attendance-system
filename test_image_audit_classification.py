
"""
Test image extraction audit classifications across pipelines A, B and C.

Uses three controlled images and one known single-face LFW image.
Does not modify the original dataset or audit outputs.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.face_pipeline import (
    extract_embedding,
    FaceNotDetectedError,
    MultipleFacesDetectedError,
    FacePipelineError,
)


TEST_IMAGE_DIR = (
    PROJECT_ROOT
    / "methodology_preparation"
    / "06_pipeline_validation"
    / "test_images"
)

LFW_SINGLE_FACE_IMAGE = (
    Path(r"D:\Study\Applied Research Project\Final Project\lfw")
    / "Aaron_Eckhart"
    / "Aaron_Eckhart_0001.jpg"
)

TEST_CASES = [
    {
        "name": "no_face_crop.png",
        "path": TEST_IMAGE_DIR / "no_face_crop.png",
        "expected": "NO_FACE",
    },
    {
        "name": "two_faces.png",
        "path": TEST_IMAGE_DIR / "two_faces.png",
        "expected": "MULTIPLE_FACES",
    },
    {
        "name": "invalid_image.jpg",
        "path": TEST_IMAGE_DIR / "invalid_image.jpg",
        "expected": "EXTRACTION_ERROR",
    },
    {
        "name": "Aaron_Eckhart_0001.jpg",
        "path": LFW_SINGLE_FACE_IMAGE,
        "expected": "SUCCESS",
    },
]

PIPELINES = ["A", "B", "C"]


def classify_image(image_path: Path, pipeline_id: str) -> str:
    """Apply the audit's extraction outcome classification."""

    try:
        extract_embedding(
            image_path=image_path,
            pipeline_id=pipeline_id,
        )
        return "SUCCESS"

    except FaceNotDetectedError:
        return "NO_FACE"

    except MultipleFacesDetectedError:
        return "MULTIPLE_FACES"

    except (FacePipelineError, FileNotFoundError):
        return "EXTRACTION_ERROR"

    except Exception as exc:
        print(
            f"Unexpected test error for {image_path.name}: "
            f"{type(exc).__name__}: {exc}"
        )
        return "UNEXPECTED_ERROR"


def main():
    for test_case in TEST_CASES:
        if not test_case["path"].is_file():
            raise FileNotFoundError(
                f"Required test image is missing: "
                f"{test_case['path']}"
            )

    print("=" * 75)
    print("IMAGE AUDIT CLASSIFICATION TEST")
    print("=" * 75)

    total_tests = 0
    passed_tests = 0

    for pipeline_id in PIPELINES:

        print()
        print(f"PIPELINE {pipeline_id}")
        print("-" * 75)

        for test_case in TEST_CASES:

            actual_status = classify_image(
                image_path=test_case["path"],
                pipeline_id=pipeline_id,
            )

            expected_status = test_case["expected"]
            passed = actual_status == expected_status

            total_tests += 1

            if passed:
                passed_tests += 1

            result = "PASS" if passed else "FAIL"

            print(
                f"{result} | {test_case['name']} | "
                f"Expected: {expected_status} | "
                f"Actual: {actual_status}"
            )

    print()
    print("=" * 75)
    print(f"TOTAL TESTS: {total_tests}")
    print(f"PASSED: {passed_tests}")
    print(f"FAILED: {total_tests - passed_tests}")
    print("=" * 75)

    if passed_tests != total_tests:
        raise SystemExit(
            "Classification tests failed. "
            "Do not start the full audit."
        )


if __name__ == "__main__":
    main()
