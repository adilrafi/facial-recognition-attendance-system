import sys
from pathlib import Path

from deepface import DeepFace


if len(sys.argv) < 2:
    print("Usage: python test_detector_inference.py <image_path>")
    sys.exit(1)

image_path = Path(sys.argv[1])

if not image_path.is_file():
    print("ERROR: Image file not found:", image_path)
    sys.exit(1)

print("Test image:", image_path)

for backend in ["mtcnn", "yolov8n"]:
    print(f"\nDetector: {backend}")

    try:
        faces = DeepFace.extract_faces(
            img_path=str(image_path),
            detector_backend=backend,
            enforce_detection=False,
            align=True
        )

        print("Faces detected:", len(faces))

        for i, face in enumerate(faces):
            print(
                f"Face {i + 1}:",
                "Area:", face.get("facial_area"),
                "Confidence:", face.get("confidence")
            )

    except Exception as error:
        print("ERROR:", type(error).__name__, str(error))
