
import sqlite3
from datetime import datetime, timezone
from getpass import getpass

from werkzeug.security import generate_password_hash

from database import get_db_connection


def create_admin():
    print("ADMIN ACCOUNT SETUP")
    print("===================")

    username = input("Enter admin username: ").strip()

    if not username:
        print("Username cannot be empty.")
        return

    password = getpass("Enter admin password: ")
    confirm_password = getpass("Confirm admin password: ")

    if len(password) < 12:
        print("Password must contain at least 12 characters.")
        return

    if password != confirm_password:
        print("Passwords do not match.")
        return

    password_hash = generate_password_hash(password)

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            """
            INSERT INTO admin_users (username, password_hash, created_at)
            VALUES (?, ?, ?)
            """,
            (
                username,
                password_hash,
                datetime.now(timezone.utc).isoformat(),
            ),
        )

        connection.commit()
        print(f"\nAdmin account '{username}' created successfully.")

    except sqlite3.IntegrityError:
        print("\nThat username already exists. Choose another username.")

    finally:
        connection.close()


if __name__ == "__main__":
    create_admin()
