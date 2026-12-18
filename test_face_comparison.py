import math

from src.models.face_comparison import (
    cosine_distance,
    verify_embeddings,
)


passed = 0
failed = 0


def check(test_name, test_function):
    global passed, failed

    try:
        test_function()
        print(f"PASS: {test_name}")
        passed += 1
    except Exception as exc:
        print(f"FAIL: {test_name} — {exc}")
        failed += 1


def expect_value_error(function):
    try:
        function()
    except ValueError:
        return

    raise AssertionError("Expected ValueError was not raised.")


def assert_close(actual, expected, tolerance=1e-12):
    assert abs(actual - expected) < tolerance, (
        f"Expected {expected}, received {actual}"
    )


# ---------------------------------------------------------
# Cosine distance calculations
# ---------------------------------------------------------

check(
    "Identical embeddings produce zero distance",
    lambda: assert_close(
        cosine_distance([1, 0, 0], [1, 0, 0]), 0.0
    ),
)

check(
    "Orthogonal embeddings produce distance 1",
    lambda: assert_close(
        cosine_distance([1, 0], [0, 1]), 1.0
    ),
)

check(
    "Opposite embeddings produce distance 2",
    lambda: assert_close(
        cosine_distance([1, 0], [-1, 0]), 2.0
    ),
)

check(
    "Different magnitudes with the same direction produce zero distance",
    lambda: assert_close(
        cosine_distance([1, 2], [2, 4]), 0.0
    ),
)


# ---------------------------------------------------------
# Verification decisions
# ---------------------------------------------------------

def test_match():
    result = verify_embeddings([1, 0], [1, 0], 0.3)
    assert result["is_match"] is True
    assert result["distance"] == 0.0


def test_non_match():
    result = verify_embeddings([1, 0], [0, 1], 0.3)
    assert result["is_match"] is False
    assert result["distance"] == 1.0


def test_threshold_boundary():
    result = verify_embeddings([1, 0], [0, 1], 1.0)
    assert result["is_match"] is True


check("Pair below threshold is classified as a match", test_match)
check("Pair above threshold is classified as a non-match", test_non_match)
check("Distance equal to threshold is classified as a match", test_threshold_boundary)


# ---------------------------------------------------------
# Input validation
# ---------------------------------------------------------

validation_tests = [
    (
        "Different embedding dimensions are rejected",
        lambda: cosine_distance([1, 0], [1, 0, 0]),
    ),
    (
        "Empty first embedding is rejected",
        lambda: cosine_distance([], [1, 0]),
    ),
    (
        "Empty second embedding is rejected",
        lambda: cosine_distance([1, 0], []),
    ),
    (
        "Zero-length embedding is rejected",
        lambda: cosine_distance([0, 0], [1, 0]),
    ),
    (
        "NaN in first embedding is rejected",
        lambda: cosine_distance([math.nan, 0], [1, 0]),
    ),
    (
        "Infinite value in first embedding is rejected",
        lambda: cosine_distance([math.inf, 0], [1, 0]),
    ),
    (
        "Infinite value in second embedding is rejected",
        lambda: cosine_distance([1, 0], [math.inf, 0]),
    ),
    (
        "Non-numerical values are rejected",
        lambda: cosine_distance(["invalid", 0], [1, 0]),
    ),
    (
        "Threshold above the valid range is rejected",
        lambda: verify_embeddings([1, 0], [1, 0], 2.1),
    ),
    (
        "Negative threshold is rejected",
        lambda: verify_embeddings([1, 0], [1, 0], -0.1),
    ),
    (
        "Non-finite threshold is rejected",
        lambda: verify_embeddings([1, 0], [1, 0], math.nan),
    ),
    (
        "Non-numerical threshold is rejected",
        lambda: verify_embeddings([1, 0], [1, 0], "invalid"),
    ),
]

for test_name, function in validation_tests:
    check(
        test_name,
        lambda function=function: expect_value_error(function),
    )


# ---------------------------------------------------------
# Final results
# ---------------------------------------------------------

print("\nCOMPARISON MODULE TEST SUMMARY")
print("==============================")
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Total:  {passed + failed}")

if failed:
    raise SystemExit(1)

print("\nAll comparison module tests passed.")
