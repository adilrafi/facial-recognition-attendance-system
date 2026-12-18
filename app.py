
import os
import sqlite3
import logging
from datetime import timedelta
from functools import wraps
from pathlib import Path
from uuid import uuid4

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
)

from flask_wtf.csrf import CSRFProtect
from PIL import Image, UnidentifiedImageError
from werkzeug.security import check_password_hash
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from database import DATABASE_PATH, get_db_connection
from src.web.registration import register_student
from src.web.attendance import verify_student_attendance
from src.models.face_pipeline import (
    FaceNotDetectedError,
    MultipleFacesDetectedError,
    FacePipelineError,
)


app = Flask(__name__)

limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)

secret_key = os.environ.get("FLASK_SECRET_KEY")

if not secret_key:
    raise RuntimeError(
        "FLASK_SECRET_KEY is missing. Set it before starting the application."
    )

app.config["SECRET_KEY"] = secret_key
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(minutes=30)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = False  # Local development only

app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

# Enable CSRF protection for POST requests.
csrf = CSRFProtect(app)

ALLOWED_EXTENSIONS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
}

MAX_IMAGE_PIXELS = 20_000_000

TEMP_UPLOAD_FOLDER = Path("data") / "temporary_uploads"


def admin_required(view_function):
    """Restrict a route to authenticated administrators."""

    @wraps(view_function)
    def decorated_function(*args, **kwargs):

        if "admin_username" not in session:
            return redirect(url_for("login"))

        return view_function(*args, **kwargs)

    return decorated_function


def validate_uploaded_image(image_path, extension):
    """
    Validate the actual image content, format and dimensions.

    Returns:
        (True, None) when valid.
        (False, error_message) when invalid.
    """

    expected_format = ALLOWED_EXTENSIONS.get(extension.lower())

    if expected_format is None:
        return False, "Please upload a JPG, JPEG or PNG photograph."

    try:
        # First pass: verify image structure and integrity.
        with Image.open(image_path) as image:
            actual_format = image.format

            if actual_format != expected_format:
                return (
                    False,
                    "The image content does not match its file extension.",
                )

            width, height = image.size

            if width <= 0 or height <= 0:
                return False, "The uploaded image has invalid dimensions."

            if width * height > MAX_IMAGE_PIXELS:
                return False, "The uploaded image dimensions are too large."

            image.verify()

        # Second pass: confirm that the image can be reopened.
        with Image.open(image_path) as image:
            image.load()

        return True, None

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        SyntaxError,
        ValueError,
    ):
        return False, "The uploaded file is not a valid image."

    except Exception:
        app.logger.exception("Unexpected error during image validation.")
        return False, "The uploaded image could not be validated."


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/login", methods=["GET", "POST"])
@limiter.limit("5 per minute", methods=["POST"])
def login():

    if "admin_username" in session:
        return redirect(url_for("home"))

    message = None

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            message = "Please enter both username and password."

        else:
            connection = get_db_connection()

            try:
                cursor = connection.cursor()

                cursor.execute(
                    """
                    SELECT username, password_hash
                    FROM admin_users
                    WHERE username = ?
                    """,
                    (username,),
                )

                admin = cursor.fetchone()

            finally:
                connection.close()

            if admin and check_password_hash(admin[1], password):
                session.clear()
                session.permanent = True
                session["admin_username"] = admin[0]

                return redirect(url_for("home"))

            message = "Invalid username or password."

    return render_template("login.html", message=message)


@app.route("/logout", methods=["POST"])
def logout():

    session.clear()

    return redirect(url_for("home"))


@app.route("/register", methods=["GET", "POST"])
@admin_required
def register():

    if request.method == "POST":

        student_id = request.form.get("student_id", "").strip()
        student_name = request.form.get("student_name", "").strip()
        photo = request.files.get("photo")

        if not student_id or not student_name:
            return render_template(
                "register.html",
                message="Please enter both student ID and name.",
                success=False,
            )

        if photo is None or photo.filename == "":
            return render_template(
                "register.html",
                message="Please select a photograph.",
                success=False,
            )

        extension = Path(photo.filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            return render_template(
                "register.html",
                message="Please upload a JPG, JPEG or PNG photograph.",
                success=False,
            )

        TEMP_UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

        temporary_image = TEMP_UPLOAD_FOLDER / f"{uuid4().hex}{extension}"

        try:
            photo.save(temporary_image)

            is_valid, validation_message = validate_uploaded_image(
                temporary_image,
                extension,
            )

            if not is_valid:
                return render_template(
                    "register.html",
                    message=validation_message,
                    success=False,
                )

            result = register_student(
                student_id=student_id,
                student_name=student_name,
                image_path=temporary_image,
            )

            return render_template(
                "register.html",
                message=(
                    f"{result['student_name']} ({result['student_id']}) "
                    "was registered successfully."
                ),
                success=True,
            )

        except FaceNotDetectedError:
            return render_template(
                "register.html",
                message=(
                    "No face was detected. Please upload a clear "
                    "photograph showing one person's face."
                ),
                success=False,
            )

        except MultipleFacesDetectedError:
            return render_template(
                "register.html",
                message=(
                    "Multiple faces were detected. Please upload "
                    "a photograph showing only one person."
                ),
                success=False,
            )

        except ValueError as exc:
            return render_template(
                "register.html",
                message=str(exc),
                success=False,
            )

        except FacePipelineError:
            app.logger.exception("Face processing failed during registration.")

            return render_template(
                "register.html",
                message=(
                    "The photograph could not be processed. "
                    "Please try another clear photograph."
                ),
                success=False,
            )

        except Exception:
            app.logger.exception("Unexpected student registration failure.")

            return render_template(
                "register.html",
                message=(
                    "Registration could not be completed. "
                    "Please try again."
                ),
                success=False,
            )

        finally:
            if temporary_image.exists():
                temporary_image.unlink()

    return render_template("register.html")


@app.route("/attendance", methods=["GET", "POST"])
def attendance():

    if request.method == "POST":

        student_id = request.form.get("student_id", "").strip()
        photo = request.files.get("photo")

        if not student_id:
            return render_template(
                "attendance.html",
                message="Please enter the student ID.",
                success=False,
            )

        if photo is None or photo.filename == "":
            return render_template(
                "attendance.html",
                message="Please select a verification photograph.",
                success=False,
            )

        extension = Path(photo.filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            return render_template(
                "attendance.html",
                message="Please upload a JPG, JPEG or PNG photograph.",
                success=False,
            )

        TEMP_UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

        temporary_image = TEMP_UPLOAD_FOLDER / f"{uuid4().hex}{extension}"

        try:
            photo.save(temporary_image)

            is_valid, validation_message = validate_uploaded_image(
                temporary_image,
                extension,
            )

            if not is_valid:
                return render_template(
                    "attendance.html",
                    message=validation_message,
                    success=False,
                )

            result = verify_student_attendance(
                student_id=student_id,
                image_path=temporary_image,
            )

            return render_template(
                "attendance.html",
                result=result,
                success=result["status"] == "verified",
            )

        except ValueError as exc:
            return render_template(
                "attendance.html",
                message=str(exc),
                success=False,
            )

        except FacePipelineError:
            app.logger.exception("Face processing failed during attendance.")

            return render_template(
                "attendance.html",
                message=(
                    "The photograph could not be processed. "
                    "Please capture another clear photograph."
                ),
                success=False,
            )

        except Exception:
            app.logger.exception("Unexpected attendance verification failure.")

            return render_template(
                "attendance.html",
                message=(
                    "Attendance verification could not be completed. "
                    "Please try again."
                ),
                success=False,
            )

        finally:
            if temporary_image.exists():
                temporary_image.unlink()

    return render_template("attendance.html")


@app.route("/records")
@admin_required
def records():

    connection = get_db_connection()
    connection.row_factory = sqlite3.Row

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                attendance.attendance_id,
                attendance.student_id,
                students.student_name,
                attendance.attendance_date,
                attendance.attendance_time,
                attendance.verification_status
            FROM attendance
            LEFT JOIN students
                ON attendance.student_id = students.student_id
            ORDER BY
                attendance.attendance_date DESC,
                attendance.attendance_time DESC,
                attendance.attendance_id DESC
        """)

        attendance_records = cursor.fetchall()

    finally:
        connection.close()

    return render_template(
        "records.html",
        records=attendance_records,
    )


if __name__ == "__main__":
    app.run(debug=False)
