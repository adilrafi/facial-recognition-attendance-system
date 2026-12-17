
"""
Face embedding comparison module for the dissertation.

This module compares two face embeddings using cosine distance.

It does not perform face detection, embedding extraction,
threshold calibration or attendance recording.
"""

import math
from typing import Any, Sequence


def _validate_vector(
    embedding: Sequence[Any],
    parameter_name: str,
) -> list[float]:
    """
    Validate and convert an embedding into a list of finite floats.
    """

    if embedding is None:
        raise ValueError(
            f"{parameter_name} must not be None."
        )

    if isinstance(embedding, (str, bytes)):
        raise ValueError(
            f"{parameter_name} must be a numerical sequence."
        )

    try:
        values = list(embedding)
    except TypeError as exc:
        raise ValueError(
            f"{parameter_name} must be a numerical sequence."
        ) from exc

    if not values:
        raise ValueError(
            f"{parameter_name} must not be empty."
        )

    converted_values = []

    for value in values:
        if isinstance(value, bool):
            raise ValueError(
                f"{parameter_name} must contain numerical values."
            )

        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"{parameter_name} contains a non-numerical value."
            ) from exc

        if not math.isfinite(number):
            raise ValueError(
                f"{parameter_name} contains NaN or infinity."
            )

        converted_values.append(number)

    return converted_values


def cosine_distance(
    embedding_1: Sequence[Any],
    embedding_2: Sequence[Any],
) -> float:
    """
    Calculate cosine distance between two face embeddings.

    Cosine distance = 1 - cosine similarity.

    Returns:
        A float between 0 and 2.

    Raises:
        ValueError:
            If embeddings are empty, invalid, have different
            dimensions or contain zero-length vectors.
    """

    vector_1 = _validate_vector(
        embedding_1,
        "embedding_1",
    )

    vector_2 = _validate_vector(
        embedding_2,
        "embedding_2",
    )

    if len(vector_1) != len(vector_2):
        raise ValueError(
            "Embedding dimensions do not match: "
            f"{len(vector_1)} and {len(vector_2)}."
        )

    dot_product = sum(
        a * b for a, b in zip(vector_1, vector_2)
    )

    norm_1 = math.sqrt(
        sum(value * value for value in vector_1)
    )

    norm_2 = math.sqrt(
        sum(value * value for value in vector_2)
    )

    if norm_1 == 0 or norm_2 == 0:
        raise ValueError(
            "Cosine distance cannot be calculated "
            "for a zero-length embedding."
        )

    similarity = dot_product / (norm_1 * norm_2)

    # Protect against minor floating-point rounding errors.
    similarity = max(-1.0, min(1.0, similarity))

    distance = 1.0 - similarity

    return distance


def verify_embeddings(
    embedding_1: Sequence[Any],
    embedding_2: Sequence[Any],
    threshold: float,
) -> dict[str, Any]:
    """
    Compare two embeddings against a supplied threshold.

    A pair is classified as a match when its cosine distance
    is less than or equal to the supplied threshold.

    The threshold must be established separately through
    the experimental calibration process.
    """

    if isinstance(threshold, bool):
        raise ValueError(
            "Threshold must be a numerical value."
        )

    try:
        threshold = float(threshold)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "Threshold must be a numerical value."
        ) from exc

    if not math.isfinite(threshold):
        raise ValueError(
            "Threshold must be finite."
        )

    if not 0.0 <= threshold <= 2.0:
        raise ValueError(
            "Cosine distance threshold must be between 0 and 2."
        )

    distance = cosine_distance(
        embedding_1,
        embedding_2,
    )

    return {
        "distance": distance,
        "threshold": threshold,
        "is_match": distance <= threshold,
        "distance_metric": "cosine",
    }
