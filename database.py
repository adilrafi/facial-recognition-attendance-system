
import sqlite3
from pathlib import Path


DATABASE_PATH = Path(__file__).parent / "data" / "attendance.db"


def get_db_connection():
    """Create a SQLite connection with foreign-key enforcement enabled."""

    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def create_database():
    """Create the student, attendance and admin user database tables."""

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                student_name TEXT NOT NULL,
                face_embedding BLOB NOT NULL,
                registration_date TEXT NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                attendance_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                attendance_date TEXT NOT NULL,
                attendance_time TEXT NOT NULL,
                verification_status TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(student_id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS admin_users (
                username TEXT PRIMARY KEY COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        connection.commit()

        print("Database and tables created successfully.")

    finally:
        connection.close()


if __name__ == "__main__":
    create_database()
