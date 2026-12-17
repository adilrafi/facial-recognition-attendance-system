
import json
import sqlite3
from contextlib import closing
from datetime import datetime

from database import get_db_connection
from src.models.face_pipeline import (
    extract_embedding,
    FaceNotDetectedError,
    MultipleFacesDetectedError,
)
from src.models.face_comparison import verify_embeddings


PIPELINE_ID = "A"
VERIFICATION_THRESHOLD = 0.5979990121903387


def verify_student_attendance(student_id, image_path):
    student_id = student_id.strip()

    if not student_id:
        raise ValueError("Student ID is required.")

    # Retrieve the registered student.
    with closing(get_db_connection()) as connection:
        connection.row_factory = sqlite3.Row

        student = connection.execute(
            """
            SELECT student_id, student_name, face_embedding
            FROM students
            WHERE student_id = ?
            """,
            (student_id,),
        ).fetchone()

    if student is None:
        raise ValueError(
            f"Student ID {student_id} is not registered."
        )

    registered_embedding = json.loads(
        student["face_embedding"].decode("utf-8")
    )

    # Extract the submitted photograph's embedding.
    try:
        extracted = extract_embedding(
            image_path=image_path,
            pipeline_id=PIPELINE_ID,
        )

    except FaceNotDetectedError:
        extracted = None
        comparison = None
        status = "manual_review"
        reason = "face_not_detected"

    except MultipleFacesDetectedError:
        extracted = None
        comparison = None
        status = "manual_review"
        reason = "multiple_faces_detected"

    else:
        comparison = verify_embeddings(
            registered_embedding,
            extracted["embedding"],
            threshold=VERIFICATION_THRESHOLD,
        )

        status = (
            "verified"
            if comparison["is_match"]
            else "manual_review"
        )

        reason = (
            "identity_verified"
            if comparison["is_match"]
            else "identity_not_matched"
        )

    # Record the attendance attempt.
    now = datetime.now().astimezone()
    attendance_date = now.date().isoformat()
    attendance_time = now.time().isoformat(timespec="seconds")

    with closing(get_db_connection()) as connection:
        connection.execute(
            """
            INSERT INTO attendance (
                student_id,
                attendance_date,
                attendance_time,
                verification_status
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                student_id,
                attendance_date,
                attendance_time,
                status,
            ),
        )

        connection.commit()

    return {
        "student_id": student["student_id"],
        "student_name": student["student_name"],
        "status": status,
        "reason": reason,
        "distance": (
            comparison["distance"]
            if comparison is not None
            else None
        ),
        "threshold": VERIFICATION_THRESHOLD,
        "is_match": (
            comparison["is_match"]
            if comparison is not None
            else False
        ),
        "pipeline": (
            extracted["pipeline_name"]
            if extracted is not None
            else None
        ),
        "embedding_dimensions": (
            extracted["embedding_dimensions"]
            if extracted is not None
            else None
        ),
        "attendance_date": attendance_date,
        "attendance_time": attendance_time,
    }
