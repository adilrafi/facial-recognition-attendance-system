
"""
Shared face-embedding extraction module for the dissertation.

Pipelines:
    A: MTCNN + Facenet512
    B: MTCNN + VGG-Face
    C: YOLOv8n + Facenet512

This module performs face detection and embedding extraction.
It does not perform identity matching or attendance recording.
"""

from pathlib import Path
from typing import Any
import math

from deepface import DeepFace


# ---------------------------------------------------------
# Pipeline configurations
# ---------------------------------------------------------

PIPELINES = {
    "A": {
        "name": "MTCNN + Facenet512",
        "detector_backend": "mtcnn",
        "model_name": "Facenet512",
        "expected_embedding_dimensions": 512,
    },
    "B": {
        "name": "MTCNN + VGG-Face",
        "detector_backend": "mtcnn",
        "model_name": "VGG-Face",
        "expected_embedding_dimensions": 4096,
    },
    "C": {
        "name": "YOLOv8n + Facenet512",
        "detector_backend": "yolov8n",
        "model_name": "Facenet512",
        "expected_embedding_dimensions": 512,
    },
}


# ---------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------

class FaceNotDetectedError(Exception):
    """Raised when no face can be detected in an image."""


class FacePipelineError(Exception):
    """Raised when face processing fails for another reason."""


class MultipleFacesDetectedError(FacePipelineError):
    """Raised when more than one face is detected."""


# ---------------------------------------------------------
# Configuration lookup
# ---------------------------------------------------------

def get_pipeline_config(pipeline_id: str) -> dict[str, Any]:
    """
    Return the configuration for a pipeline.

    Valid pipeline IDs: A, B, C.
    """

    if not isinstance(pipeline_id, str):
        raise ValueError(
            "Pipeline ID must be a string. Valid options are A, B and C."
        )

    pipeline_id = pipeline_id.strip().upper()

    if pipeline_id not in PIPELINES:
        raise ValueError(
            f"Unknown pipeline ID: {pipeline_id}. "
            "Valid options are A, B and C."
        )

    return PIPELINES[pipeline_id].copy()


# ---------------------------------------------------------
# No-face error classification
# ---------------------------------------------------------

def _is_no_face_detection_error(error: ValueError) -> bool:
    """
    Identify the known DeepFace no-face detection error.

    This classification depends on DeepFace's exception message.
    If the DeepFace version changes its wording, this function
    must be reviewed and tested again.
    """

    error_message = str(error).casefold()

    return "face could not be detected" in error_message


# ---------------------------------------------------------
# Embedding validation
# ---------------------------------------------------------

def _validate_embedding(
    embedding: Any,
    expected_dimensions: int,
    pipeline_id: str,
) -> None:
    """
    Validate embedding dimensions and numerical values.
    """

    if embedding is None:
        raise FacePipelineError(
            f"No embedding was returned for pipeline {pipeline_id}."
        )

    try:
        actual_dimensions = len(embedding)
    except TypeError as exc:
        raise FacePipelineError(
            f"Invalid embedding structure for pipeline {pipeline_id}."
        ) from exc

    if actual_dimensions == 0:
        raise FacePipelineError(
            f"Empty embedding returned by pipeline {pipeline_id}."
        )

    if actual_dimensions != expected_dimensions:
        raise FacePipelineError(
            f"Unexpected embedding dimensions for pipeline "
            f"{pipeline_id}: expected {expected_dimensions}, "
            f"received {actual_dimensions}."
        )

    try:
        values_are_finite = all(
            math.isfinite(float(value))
            for value in embedding
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise FacePipelineError(
            f"Embedding contains invalid numerical values "
            f"for pipeline {pipeline_id}."
        ) from exc

    if not values_are_finite:
        raise FacePipelineError(
            f"Embedding contains NaN or infinite values "
            f"for pipeline {pipeline_id}."
        )


# ---------------------------------------------------------
# Face embedding extraction
# ---------------------------------------------------------

def extract_embedding(
    image_path: str | Path,
    pipeline_id: str,
) -> dict[str, Any]:
    """
    Detect a face and extract its embedding.

    Exactly one face must be detected.

    Returns:
        A dictionary containing pipeline details, the embedding,
        embedding dimensions, face location and confidence.

    Raises:
        FileNotFoundError:
            The specified image file does not exist.

        FaceNotDetectedError:
            No face was detected.

        MultipleFacesDetectedError:
            More than one face was detected.

        FacePipelineError:
            Image processing or embedding validation failed.
    """

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image file does not exist: {image_path}"
        )

    config = get_pipeline_config(pipeline_id)
    normalised_pipeline_id = pipeline_id.strip().upper()

    try:
        results = DeepFace.represent(
            img_path=str(image_path),
            model_name=config["model_name"],
            detector_backend=config["detector_backend"],
            enforce_detection=True,
            align=True,
            normalization="base",
            max_faces=2,
        )

    except ValueError as exc:
        if _is_no_face_detection_error(exc):
            raise FaceNotDetectedError(
                f"No face detected in: {image_path}"
            ) from exc

        raise FacePipelineError(
            f"DeepFace could not process {image_path}: {exc}"
        ) from exc

    except Exception as exc:
        raise FacePipelineError(
            f"Unexpected processing error for {image_path}: {exc}"
        ) from exc

    if not results:
        raise FaceNotDetectedError(
            f"No face detected in: {image_path}"
        )

    if len(results) > 1:
        raise MultipleFacesDetectedError(
            f"Expected exactly one face but detected multiple "
            f"faces (at least 2) in: {image_path}"
        )

    result = results[0]

    if not isinstance(result, dict):
        raise FacePipelineError(
            f"Unexpected face result structure for: {image_path}"
        )

    embedding = result.get("embedding")

    _validate_embedding(
        embedding=embedding,
        expected_dimensions=config["expected_embedding_dimensions"],
        pipeline_id=normalised_pipeline_id,
    )

    return {
        "pipeline_id": normalised_pipeline_id,
        "pipeline_name": config["name"],
        "image_path": str(image_path),
        "detector_backend": config["detector_backend"],
        "model_name": config["model_name"],
        "embedding": embedding,
        "embedding_dimensions": len(embedding),
        "facial_area": result.get("facial_area"),
        "face_confidence": result.get("face_confidence"),
    }
