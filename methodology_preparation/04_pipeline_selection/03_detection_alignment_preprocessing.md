# Detection, Alignment and Preprocessing: Methodology Preparation Record

**Project:** Design and Evaluation of a Web-Based Facial Recognition System for Student Attendance Management in Online Learning Environments

**Preparation area:** 04 – Pipeline Selection

**Date:** 16 November 2026

**Framework:** DeepFace 0.0.105

## 1. Purpose

This document records the detection, facial alignment and image preprocessing procedures examined during the technical preparation of the three candidate face-verification pipelines.

The purpose of this preparation was to understand how DeepFace processes input images before passing them to the recognition models. It also establishes the common settings used in the preliminary verification tests and identifies differences between the candidate pipelines.

The findings are based on inspection of the installed DeepFace source code and successful preliminary tests using original LFW images. These preliminary tests confirm that the configurations can execute, but they do not establish their comparative accuracy or robustness.

## 2. Candidate face-verification pipelines

Three face-verification configurations were selected, technically validated and evaluated using the common DeepFace framework.

| Pipeline | Face detector | Recognition model |
|---|---|---|
| A | MTCNN | FaceNet512 |
| B | MTCNN | VGG-Face |
| C | YOLOv8n | FaceNet512 |

The configurations support two useful comparisons:

- Pipeline A versus Pipeline B compares two recognition models while keeping MTCNN as the detector.
- Pipeline A versus Pipeline C compares two detection configurations while keeping FaceNet512 as the recognition model.

However, detector comparisons should not be interpreted as completely isolated detector effects. Different bounding boxes and facial landmarks can produce different face crops and alignment results, which may also influence recognition performance.

Pipeline C was technically validated using the YOLOv8n ONNX detector and included in the final experiments. A subsequent investigation examined its substantially higher no-face-found rate under combined-severe degradation. The original experimental results were retained.

## 3. Face detection

Face detection identifies the facial region within an input image and provides information about its location.

The two detection approaches selected are:

**MTCNN**

MTCNN is a multi-stage face detector. In the preliminary test, it successfully detected one face in the selected LFW image and returned a bounding box and facial landmarks.

**YOLOv8n-face**

The YOLOv8n face detector also successfully detected one face in the same preliminary image. It returned a bounding box and five facial landmarks.

The single-image smoke test produced the following observations:

| Detector | Detected faces | Confidence reported |
|---|---:|---:|
| MTCNN | 1 | 1.00 |
| YOLOv8n | 1 | 0.86 |

These values are observations from one image only. They are not evidence that one detector is more accurate than the other. Detection confidence should also not be interpreted as a probability of correct identity recognition.

### Detection enforcement

The preliminary verification script explicitly uses:

`enforce_detection=True`

This means that an image in which the detector cannot find a face is treated as a detection failure rather than silently being processed as though the entire image were a valid face crop.

This setting is important for the planned evaluation because the no-face-found outcome is one of the research performance measures.

## 4. Facial alignment

Facial alignment attempts to correct the orientation of a detected face using the positions of facial landmarks, particularly the eyes.

The preliminary verification script explicitly enables alignment:

`align=True`

Inspection of the DeepFace source code established that its alignment procedure uses eye coordinates to calculate the rotation angle. The image is then rotated using OpenCV's affine transformation function.

If the required eye coordinates are unavailable, the alignment function returns the original image without applying rotation.

The inspected detection implementation can also attempt to locate missing eye coordinates using OpenCV for non-OpenCV detector backends.

Therefore, enabling alignment does not guarantee that every face will actually be rotated. The availability and validity of facial landmarks influence whether alignment can be applied.

The two detectors may also produce different facial crops because their bounding boxes and landmarks can differ. These differences should be considered when interpreting the results.

## 5. Face extraction and colour handling

The inspected DeepFace implementation uses the following default settings in face extraction:

- `grayscale=False`
- `color_face='rgb'`
- `normalize_face=True`
- `expand_percentage=0`

The preliminary verification script does not override the face-extraction normalisation setting. Consequently, the framework's default `normalize_face=True` behaviour is retained.

The detected face is returned in RGB format. The representation module subsequently converts it to BGR before resizing and passing it through the model preprocessing functions.

The face-extraction normalisation operation scales pixel values to the range 0–1 when required.

This operation should be distinguished from the additional model-input normalisation described in the next section.

## 6. Image resizing and model-input dimensions

The recognition models require different input image dimensions.

Runtime inspection of the loaded models confirmed the following specifications:

| Recognition model | Input dimensions | Embedding dimensions |
|---|---:|---:|
| FaceNet512 | 160 × 160 | 512 |
| VGG-Face | 224 × 224 | 4,096 |

The embedding is a numerical representation of a face generated by the recognition model.

Inspection of DeepFace's `resize_image()` function established that it attempts to preserve the original face crop's aspect ratio. It calculates a scaling factor, resizes the image proportionally and adds black padding where necessary to reach the target dimensions.

The resulting image is converted to `float32` and given a batch dimension before being passed to the recognition model.

This means that the two recognition models receive different input dimensions, as required by their respective architectures.

## 7. Model-input normalisation

The preliminary verification script explicitly specifies:

`normalization="base"`

Inspection of the installed DeepFace preprocessing source code confirmed that the `base` option returns the input image unchanged at this particular normalisation stage.

DeepFace also provides other normalisation methods, including `Facenet`, `Facenet2018`, `VGGFace` and `VGGFace2`, which apply different transformations.

For this preliminary configuration, no additional model-input transformation is applied through the `normalize_input()` function.

It is important not to confuse this with face-extraction scaling. The framework's default face-extraction operation can already have scaled pixel values to 0–1 before the `base` normalisation function is called.

The same `base` setting is currently used for all three candidate pipelines. This is the observed configuration in the preliminary verification script, not a claim that it is necessarily the optimal model-specific preprocessing choice. Its suitability should be considered when finalising the experimental protocol.

## 8. Common verification settings

The preliminary verification script uses the following settings for all three pipelines:

| Setting | Value |
|---|---|
| Framework | DeepFace 0.0.105 |
| Execution backend | ONNX Runtime |
| Execution device | CPU |
| Distance metric | Cosine |
| Alignment | Enabled |
| Additional normalisation | `base` |
| Detection enforcement | Enabled |
| Anti-spoofing | Disabled |
| Threshold argument | `None` (framework default) |

Using a common set of settings helps maintain consistency between the candidate configurations.

The threshold setting requires particular attention. In the preliminary smoke test, `threshold=None` allowed DeepFace to use its default threshold for the selected recognition model and distance metric. These framework defaults were used only to confirm that the pipelines could execute and produce verification results.

For the final experiments, a separate cosine-distance threshold was calibrated for each pipeline using the common Development comparison set. The thresholds were:

| Pipeline | Calibrated threshold |
|---|---:|
| A – MTCNN + FaceNet512 | 0.597999 |
| B – MTCNN + VGG-Face | 0.734907 |
| C – YOLOv8n + FaceNet512 | 0.599925 |

The calibrated thresholds were kept fixed during clean and degraded Test evaluation. Test data were not used to select or adjust these thresholds.

## 9. Preliminary implementation verification

The three candidate pipelines were tested using one genuine pair and one impostor pair from the original LFW dataset.

All six verification calls completed successfully.

The test established that:

- Both MTCNN and YOLOv8n can be used with the selected DeepFace recognition models in the current environment.
- FaceNet512 and VGG-Face can load and generate embeddings.
- All three candidate configurations can perform cosine-distance verification.
- The framework returns verification distances, thresholds, confidence information and facial-area information.

These results are preliminary smoke-test observations only. Two comparison pairs are insufficient to estimate false acceptance, false rejection or overall recognition performance.

The results must not be presented as evidence that one pipeline is superior.

## 10. Methodological limitations

Several limitations must be considered when interpreting the experiment.

### 10.1 Pre-cropped LFW images

The LFW dataset contains pre-cropped face images rather than complete webcam scenes.

Consequently, the research evaluates the behaviour of the selected pipelines on degraded face images. It does not provide a complete evaluation of face detection in a real online classroom environment.

This limitation should be acknowledged when discussing the applicability of the findings to home-webcam attendance systems.

### 10.2 Simulated image degradation

The proposed degradation experiments will simulate selected home-webcam conditions, such as reduced brightness, reduced resolution, blur, compression and noise.

These transformations provide a controlled way to examine recognition robustness. However, simulated degradation cannot reproduce every variation found in actual webcams, lighting environments, camera hardware or student behaviour.

### 10.3 Detector and alignment differences

Different detectors may produce different bounding boxes and facial landmarks. These differences can influence alignment and the resulting face crop.

Therefore, observed differences between pipelines may reflect the combined effects of detection, alignment and recognition rather than recognition-model performance alone.

### 10.4 CPU-based execution

The current implementation runs on CPU through ONNX Runtime. Execution time may differ from implementations using GPUs or other hardware.

Any timing results should therefore be interpreted in the context of the experimental hardware and software environment.

### 10.5 Anti-spoofing

Anti-spoofing is disabled in the current verification script. The experiment therefore does not establish resistance to photographs, replay attacks or other presentation attacks.

This limitation should be reflected in the system's security discussion.

## 11. Methodological Decisions and Final Status

| Decision | Final status |
|---|---|
| Use three face-verification pipelines | Selected and evaluated |
| Use DeepFace as the common framework | Confirmed |
| Use MTCNN for Pipelines A and B | Confirmed and evaluated |
| Use YOLOv8n for Pipeline C | Technically validated and evaluated |
| Use ONNX Runtime for the current execution environment | Confirmed |
| Enable facial alignment | Confirmed in the final extraction configuration |
| Retain default face-extraction scaling | Confirmed from the inspected implementation |
| Use `base` additional normalisation | Confirmed in the final extraction configuration |
| Use cosine distance | Confirmed |
| Enforce face detection | Confirmed |
| Require exactly one detected face for successful extraction | Confirmed in the extraction implementation |
| Use model-specific input dimensions | Confirmed at runtime |
| Use framework default thresholds for final evaluation | Not used |
| Calibrate separate thresholds using Development data | Completed |
| Evaluate on held-out Test comparisons | Completed |
| Apply controlled image degradation | Completed |
| Evaluate clean and degraded conditions | Completed |
| Investigate the Pipeline C combined-severe detection anomaly | Completed; original results retained |
| Implement the web-based attendance artefact | Completed and functionally tested |
| Complete final statistical interpretation and methodological review | Pending |

## 12. Evidence and files

The following evidence supports this preparation record:

1. Inspection of `deepface/modules/detection.py`, including face extraction, colour conversion, alignment and landmark handling.
2. Inspection of `deepface/modules/representation.py`, including face extraction, resizing, normalisation and batching.
3. Inspection of `deepface/modules/preprocessing.py`, including `normalize_input()` and `resize_image()`.
4. `test_pipeline_verification.py` – preliminary verification script.
5. `02_initial_verification_smoke_test.txt` – preliminary verification report.
6. `test_model_input_shapes.py` – runtime model input and output dimension test.

## 13. Conclusion

The technical inspection and preliminary tests established that all three selected face-verification configurations could operate within the current DeepFace environment.

The final experimental configurations used MTCNN with FaceNet512, MTCNN with VGG-Face, and YOLOv8n with FaceNet512. Their extraction settings, model dimensions and embedding structures were verified during technical preparation.

Development thresholds were calibrated separately for each pipeline and kept fixed during clean and degraded Test evaluation. The original LFW images were also used to generate controlled degradation conditions, allowing the pipelines to be compared under consistent experimental conditions.

The evaluation identified differences between the pipelines, including a substantial increase in face-detection failures for Pipeline C under combined-severe degradation. This finding was investigated and retained as part of the experimental results.

The completed experiments provide the technical evidence needed to inform the web-based attendance artefact, which has also been implemented and functionally tested using Pipeline A. The remaining work involves final statistical interpretation, a review of the methodology against the completed implementation, and finalisation of Chapter 3.
