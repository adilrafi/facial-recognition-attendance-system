
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from src.models.face_pipeline import extract_embedding
from database import get_db_connection


PIPELINE_ID = "A"


def register_student(
    student_id: str,
    student_name: str,
    image_path: str | Path,
) -> dict:
    """
    Register a student using a facial image.

    The image is processed using Pipeline A.
    Only the facial embedding is stored in the database.
    """

    student_id = student_id.strip()
    student_name = student_name.strip()

    if not student_id or not student_name:
        raise ValueError("Student ID and name are required.")

    # Check whether the student is already registered.
    with closing(get_db_connection()) as connection:
        existing_student = connection.execute(
            "SELECT student_id FROM students WHERE student_id = ?",
            (student_id,),
        ).fetchone()

    if existing_student:
        raise ValueError(
            f"Student ID {student_id} is already registered."
        )

    # Extract the facial embedding using the existing pipeline.
    result = extract_embedding(
        image_path=image_path,
        pipeline_id=PIPELINE_ID,
    )

    # Convert the embedding into bytes for SQLite storage.
    embedding_data = json.dumps(
        result["embedding"]
    ).encode("utf-8")

    registration_date = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    # Save the student and embedding.
    try:
        with closing(get_db_connection()) as connection:
            connection.execute(
                """
                INSERT INTO students (
                    student_id,
                    student_name,
                    face_embedding,
                    registration_date
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    student_id,
                    student_name,
                    embedding_data,
                    registration_date,
                ),
            )

            connection.commit()

    except sqlite3.IntegrityError as exc:
        raise ValueError(
            f"Could not register student {student_id}. "
            "The student ID may already exist."
        ) from exc

    return {
        "student_id": student_id,
        "student_name": student_name,
        "registration_date": registration_date,
        "pipeline": result["pipeline_name"],
        "embedding_dimensions": result["embedding_dimensions"],
        "status": "registered",
    }
