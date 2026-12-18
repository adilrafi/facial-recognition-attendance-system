
from src.models.threshold_calibration import select_eer_threshold


passed = 0
failed = 0


def check(name, test_function):
    global passed, failed

    try:
        test_function()
        print(f"PASS: {name}")
        passed += 1
    except Exception as exc:
        print(f"FAIL: {name} — {exc}")
        failed += 1


def expect_value_error(function):
    try:
        function()
    except ValueError:
        return

    raise AssertionError("Expected ValueError was not raised.")


def test_perfect_separation():
    result = select_eer_threshold(
        genuine_distances=[0.1, 0.2],
        impostor_distances=[0.8, 0.9],
    )

    assert result["threshold"] == 0.5
    assert result["far"] == 0.0
    assert result["frr"] == 0.0
    assert result["eer_estimate"] == 0.0


def test_equal_error_point():
    result = select_eer_threshold(
        genuine_distances=[0.2, 0.6],
        impostor_distances=[0.4, 0.8],
    )

    assert result["threshold"] == 0.5
    assert result["far"] == 0.5
    assert result["frr"] == 0.5
    assert result["eer_estimate"] == 0.5


def test_all_genuine_distances_are_low():
    result = select_eer_threshold(
        genuine_distances=[0.1, 0.2],
        impostor_distances=[0.7, 0.8],
    )

    assert result["far"] == 0.0
    assert result["frr"] == 0.0


def test_all_impostor_distances_are_high():
    result = select_eer_threshold(
        genuine_distances=[0.1, 0.2],
        impostor_distances=[0.7, 0.8],
    )

    assert result["threshold"] < 0.7


def test_result_contains_required_fields():
    result = select_eer_threshold(
        genuine_distances=[0.2, 0.6],
        impostor_distances=[0.4, 0.8],
    )

    required = {
        "threshold",
        "far",
        "frr",
        "eer_estimate",
        "absolute_error_difference",
    }

    assert required.issubset(result.keys())


def test_empty_genuine_distances_are_rejected():
    expect_value_error(
        lambda: select_eer_threshold(
            genuine_distances=[],
            impostor_distances=[0.5, 0.8],
        )
    )


def test_empty_impostor_distances_are_rejected():
    expect_value_error(
        lambda: select_eer_threshold(
            genuine_distances=[0.1, 0.2],
            impostor_distances=[],
        )
    )


def test_out_of_range_distance_is_rejected():
    expect_value_error(
        lambda: select_eer_threshold(
            genuine_distances=[0.1, 2.1],
            impostor_distances=[0.8, 0.9],
        )
    )


def test_nan_distance_is_rejected():
    expect_value_error(
        lambda: select_eer_threshold(
            genuine_distances=[0.1, float("nan")],
            impostor_distances=[0.8, 0.9],
        )
    )


def test_infinite_distance_is_rejected():
    expect_value_error(
        lambda: select_eer_threshold(
            genuine_distances=[0.1, 0.2],
            impostor_distances=[0.8, float("inf")],
        )
    )


check("Perfectly separated genuine and impostor distances", test_perfect_separation)
check("Equal Error Rate selection", test_equal_error_point)
check("Low genuine distances are accepted", test_all_genuine_distances_are_low)
check("Threshold remains below high impostor distances", test_all_impostor_distances_are_high)
check("Calibration result contains required fields", test_result_contains_required_fields)
check("Empty genuine distances are rejected", test_empty_genuine_distances_are_rejected)
check("Empty impostor distances are rejected", test_empty_impostor_distances_are_rejected)
check("Out-of-range distances are rejected", test_out_of_range_distance_is_rejected)
check("NaN distances are rejected", test_nan_distance_is_rejected)
check("Infinite distances are rejected", test_infinite_distance_is_rejected)


print("\nTHRESHOLD CALIBRATION TEST SUMMARY")
print("==================================")
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Total:  {passed + failed}")

if failed:
    raise SystemExit(1)

print("\nAll threshold calibration tests passed.")
