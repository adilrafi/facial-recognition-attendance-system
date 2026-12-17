**Methodological Decisions**


**1. Use of Single-Image LFW Identities**

Decision: The experiment uses the original, unaligned LFW dataset without generating additional genuine verification identities through augmentation of single-image identities.

Reason: The dataset contains 5,749 identities, of which 1,680 have at least two original images and 4,069 have only one. Genuine face verification requires two distinct images belonging to the same identity. Applying transformations to a single photograph does not create an independent capture. Using transformed versions of the same photograph as separate genuine samples could artificially increase similarity and make the evaluation less representative of genuine verification between different captures.

Treatment of single-image identities: Single-image identities were not used to create genuine comparisons. They were included in impostor comparisons where the comparison involved different identities and satisfied the established comparison-selection rules.

Image degradation approach: Controlled degradation techniques, including reduced brightness, reduced resolution, blur, JPEG compression and image noise, were applied individually and in combination to selected probe images to simulate challenging home-webcam image conditions. The original images remained unchanged.

Data separation: The Development and Test datasets were separated at identity level to prevent the same person from appearing in both groups. Original and derived images remain associated with their source identity and split.

Methodological justification: This approach preserves the distinction between independent identity captures and synthetically transformed images. It also aligns the dataset preparation process with the project's aim of evaluating face-verification reliability under simulated home-webcam conditions.

Status: Confirmed and applied during dataset preparation and experimental evaluation.

**2. YOLOv8n Combined-Severe Detection Anomaly**

During the combined-severe image degradation evaluation, Pipeline C (YOLOv8n + FaceNet512) recorded a substantially higher no-face-found rate than Pipelines A and B. The results showed that only 112 of the 4,631 probe images (2.42%) were successfully processed by Pipeline C, while 4,519 images (97.58%) resulted in a no-face-found outcome. Pipelines A and B, both using MTCNN, recorded 4,409 successful extractions, 171 no-face-found outcomes and 51 multiple-face outcomes each.

A follow-up investigation confirmed that the Pipeline C failures occurred during face detection, before embedding extraction and identity comparison.

The installed DeepFace implementation was verified to load the YOLOv8n ONNX detector using ONNX Runtime. The default detection confidence threshold was 0.25, and no project-level confidence override was identified. The current PowerShell environment also had no `YOLO_MIN_DETECTION_CONFIDENCE` override set. However, the historical environment-variable setting at the time of the original evaluation could not be independently confirmed.

A diagnostic test reproduced the detection failure on one combined-severe image for which MTCNN successfully detected a face. This provided further evidence that the observed failure occurred at the detection stage rather than during FaceNet512 identity matching. However, this was a limited diagnostic test and does not establish the cause of every Pipeline C detection failure.

The original experimental results were retained without changing the detector configuration or recalibrating thresholds using Test data. The finding is interpreted as a limitation of Pipeline C under the tested combined-severe conditions, while recognising that the results may also be influenced by detector implementation and preprocessing differences.

**Status:** Investigation completed. Original experimental results retained without modification.

