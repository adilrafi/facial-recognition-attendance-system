
from datetime import datetime
from pathlib import Path

from deepface import DeepFace

# Original LFW image paths
genuine_pair = (
    "Genuine",
    r"D:\Study\Applied Research Project\Final Project\lfw\Aaron_Peirsol\Aaron_Peirsol_0001.jpg",
    r"D:\Study\Applied Research Project\Final Project\lfw\Aaron_Peirsol\Aaron_Peirsol_0002.jpg",
)

impostor_pair = (
    "Impostor",
    r"D:\Study\Applied Research Project\Final Project\lfw\Aaron_Peirsol\Aaron_Peirsol_0001.jpg",
    r"D:\Study\Applied Research Project\Final Project\lfw\Aaron_Sorkin\Aaron_Sorkin_0001.jpg",
)

# Three proposed verification pipelines
pipelines = [
    {
        "name": "Pipeline A",
        "detector": "mtcnn",
        "recognition_model": "Facenet512",
    },
    {
        "name": "Pipeline B",
        "detector": "mtcnn",
        "recognition_model": "VGG-Face",
    },
    {
        "name": "Pipeline C",
        "detector": "yolov8n",
        "recognition_model": "Facenet512",
    },
]

pairs = [genuine_pair, impostor_pair]

report_dir = Path("methodology_preparation/04_pipeline_selection")
report_dir.mkdir(parents=True, exist_ok=True)

report_path = report_dir / "02_initial_verification_smoke_test.txt"

lines = []

def record(message=""):
    print(message)
    lines.append(str(message))


record("INITIAL FACE VERIFICATION SMOKE TEST")
record("=" * 45)
record(f"Date: {datetime.now().isoformat(timespec='seconds')}")
record("Framework: DeepFace 0.0.105")
record("Backend: ONNX Runtime")
record("Execution device: CPU")
record("Distance metric: cosine")
record("Alignment: enabled")
record("Normalisation: base")
record("Enforce detection: True")
record("Anti-spoofing: False")
record("Threshold: DeepFace default (preliminary test only)")
record("")

for pipeline in pipelines:
    record("=" * 45)
    record(pipeline["name"])
    record(f"Detector: {pipeline['detector']}")
    record(f"Recognition model: {pipeline['recognition_model']}")

    for pair_name, image1, image2 in pairs:
        record("")
        record(f"Comparison type: {pair_name}")
        record(f"Image 1: {Path(image1).name}")
        record(f"Image 2: {Path(image2).name}")

        try:
            result = DeepFace.verify(
                img1_path=image1,
                img2_path=image2,
                model_name=pipeline["recognition_model"],
                detector_backend=pipeline["detector"],
                distance_metric="cosine",
                enforce_detection=True,
                align=True,
                normalization="base",
                silent=False,
                threshold=None,
                anti_spoofing=False,
            )

            record("Status: SUCCESS")
            record(f"Verified: {result.get('verified')}")
            record(f"Distance: {result.get('distance')}")
            record(f"Threshold: {result.get('threshold')}")
            record(f"Confidence: {result.get('confidence')}")
            record(f"Time (seconds): {result.get('time')}")
            record(f"Facial areas: {result.get('facial_areas')}")

        except Exception as error:
            record("Status: FAILED")
            record(f"Error type: {type(error).__name__}")
            record(f"Error message: {error}")

        record("-" * 45)

report_path.write_text("\n".join(lines), encoding="utf-8")

print("")
print("Report saved to:", report_path.resolve())
