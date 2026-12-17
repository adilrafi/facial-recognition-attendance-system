# Metrics and Statistical Approach



## 1. Purpose



This document records the metrics and evaluation approach used to assess the three face-verification pipelines under clean and simulated home-webcam image conditions.



The evaluation examines false acceptance, false rejection, face-detection failures and the need for manual assistance. It also documents how decision thresholds were calibrated, how the common comparison sets were selected and how the results should be interpreted.



The three evaluated pipelines are:



- **Pipeline A:** MTCNN + FaceNet512

- **Pipeline B:** MTCNN + VGG-Face

- **Pipeline C:** YOLOv8n + FaceNet512



All three pipelines use cosine distance for comparing facial embeddings.



## 2. Evaluation datasets and comparison sets



The original LFW dataset was divided into Development and Test groups at identity level using random seed `20261113`.



- Development: 1,725 identities.

- Test: 4,024 identities.

- Shared identities between the two groups: zero.



The original comparison-pair generation produced 49,643 comparisons, consisting of 4,883 genuine comparisons and 44,760 impostor comparisons.



For the final comparative evaluation, common comparison sets were prepared. A comparison was eligible only when both its reference and probe images had successful face extraction in all three pipelines.



This common eligibility rule ensured that the three pipelines were evaluated using the same comparisons. It also meant that comparisons involving unsuccessful extraction in any pipeline were excluded from the conditional matcher evaluation.



The final common comparison sets contained:



| Comparison set | Genuine | Impostor | Total |

|---|---:|---:|---:|

| Development | 836 | 7,410 | 8,246 |

| Test | 1,992 | 17,256 | 19,248 |



The Test comparison set contained 4,631 unique degraded probe images for the degradation experiments and 872 unique reference images.



The common comparison sets support a controlled comparison of recognition performance. However, the exclusion of unsuccessful extraction cases means that conditional matcher metrics alone do not represent the complete operational performance of each pipeline. Detection failures are therefore also reported separately.



## 3. Development threshold calibration



Each pipeline uses a cosine-distance threshold to determine whether two facial embeddings represent the same identity.



The thresholds were calibrated using the common Development comparison set and the original clean LFW images. The calibration aimed to identify a threshold close to the equal error rate (EER), where the false acceptance rate and false rejection rate are approximately equal.



The final thresholds were:



| Pipeline | Recognition model | Detector | Development threshold |

|---|---|---|---:|

| A | FaceNet512 | MTCNN | 0.597999 |

| B | VGG-Face | MTCNN | 0.734907 |

| C | FaceNet512 | YOLOv8n | 0.599925 |

The full-precision threshold values were retained in the calibration records and used in the experimental evaluation; the values above are rounded for presentation.


The thresholds were determined using 836 genuine and 7,410 impostor Development comparisons.



The same calibrated threshold for each pipeline was retained throughout clean and degraded Test evaluation. Test data were not used to adjust or recalibrate the thresholds.



A pair was classified as a match when its cosine distance was less than or equal to the relevant pipeline's threshold. A distance above the threshold resulted in a rejection.



## 4. Verification and classification metrics



The evaluation uses the following classification outcomes:



- **True Positive (TP):** A genuine pair correctly accepted as a match.

- **False Positive (FP):** An impostor pair incorrectly accepted as a match.

- **True Negative (TN):** An impostor pair correctly rejected.

- **False Negative (FN):** A genuine pair incorrectly rejected.



The following metrics are calculated.



### 4.1 False Acceptance Rate (FAR)



FAR measures the proportion of impostor comparisons incorrectly accepted as genuine matches.



FAR = FP / (FP + TN)



A lower FAR indicates fewer incorrect acceptances of different identities.



### 4.2 False Rejection Rate (FRR)



FRR measures the proportion of genuine comparisons incorrectly rejected.



FRR = FN / (FN + TP)



A lower FRR indicates that fewer genuine comparisons are incorrectly rejected.



### 4.3 Precision



Precision measures the proportion of accepted matches that are genuinely correct.



Precision = TP / (TP + FP)



Higher precision indicates that a greater proportion of accepted matches are genuine.



### 4.4 Recall



Recall measures the proportion of genuine comparisons correctly accepted.



Recall = TP / (TP + FN)



In this evaluation, recall is also equivalent to the genuine acceptance rate.



### 4.5 Specificity



Specificity measures the proportion of impostor comparisons correctly rejected.



Specificity = TN / (TN + FP)



### 4.6 Accuracy



Accuracy measures the proportion of all comparisons classified correctly.



Accuracy = (TP + TN) / (TP + FP + TN + FN)



### 4.7 F1-score



The F1-score is the harmonic mean of precision and recall.



F1 = 2 × (Precision × Recall) / (Precision + Recall)



### 4.8 Balanced Accuracy



Balanced accuracy is the average of recall and specificity.



Balanced Accuracy = (Recall + Specificity) / 2



It gives equal weight to the genuine and impostor classes and is useful when the comparison set contains different numbers of genuine and impostor comparisons.



## 5. Face-detection and extraction outcomes



Face detection and embedding extraction take place before identity comparison. A pipeline may therefore fail before the recognition model can make a verification decision.



The extraction outcomes recorded in the experiments include:



- **SUCCESS:** Exactly one face was detected and a valid embedding was extracted.

- **NO_FACE:** No face was detected.

- **MULTIPLE_FACES:** More than one face was detected, so the image was not accepted for single-person verification.

- **EXTRACTION_ERROR:** An unexpected extraction or processing error occurred.



The no-face-found rate is calculated as:



No-face-found rate = Number of unique probe images with a NO_FACE outcome / Total unique evaluated probe images × 100


For each degraded Test condition, the denominator is 4,631 unique probe images. Clean-image extraction outcomes are assessed separately using the relevant original-image evaluation records.


Multiple-face outcomes and other extraction errors are reported separately where applicable.



These outcomes are important because a failure to detect a face is different from a recognition model incorrectly accepting or rejecting an identity.



## 6. Conditional and end-to-end evaluation



Two forms of verification results are considered to distinguish recognition performance from the operational outcome of the complete pipeline.



### 6.1 Conditional matcher metrics



Conditional matcher metrics are calculated only for comparisons where the probe image, whether clean or degraded, was successfully processed and a valid embedding was available.



These metrics show how the recognition model performs when face extraction succeeds.



They do not include comparisons for which face extraction failed.



### 6.2 End-to-end operational metrics


The end-to-end evaluation considers both successful verification and failures during face extraction.

- Conditional matcher metrics: FAR and FRR are calculated using comparisons for which the required face extraction succeeded.

- Extraction outcomes: NO_FACE, MULTIPLE_FACES and EXTRACTION_ERROR outcomes are reported separately.

- Unsuccessful automatic verification: The number and proportion of comparisons or unique probe images for which automatic verification could not be completed are reported separately.

Extraction failures are treated as unsuccessful automatic processing rather than as genuine or impostor verification decisions. They are therefore not counted as true negatives or false negatives in the conditional matcher metrics.

This approach distinguishes recognition performance from the ability of the complete pipeline to process an image successfully.



## 7. Potential manual-assistance rate



The Potential manual-assistance rate represents the proportion of unique degraded probe images that did not produce a successful face extraction.



It is calculated as:


Potential manual-assistance rate = Number of unique probes with unsuccessful extraction / Total unique evaluated probes × 100


The denominator for each pipeline and degradation condition in the Test evaluation is 4,631 unique probe images.

Images with a successful extraction do not contribute to this measure. Images resulting in NO_FACE, MULTIPLE_FACES or EXTRACTION_ERROR are counted as unsuccessful automatic processing and may require an alternative attendance process.

This measure indicates the proportion of images for which automatic verification could not be completed. It does not represent actual human intervention or measure the outcome or accuracy of a human review process.



## 8. Clean and degraded Test evaluation



The clean Test evaluation used the original LFW probe images and the fixed Development thresholds.



The degraded Test evaluation used the same common Test comparison set and the same Development thresholds. The original clean reference images were retained, while the probe images were replaced with their corresponding degraded versions.



Eighteen degradation conditions were evaluated:



- Three low-brightness levels.

- Three reduced-resolution levels.

- Three blur levels.

- Three JPEG-compression levels.

- Three image-noise levels.

- Three combined degradation conditions.



The combined conditions applied brightness reduction, resolution reduction, blur, noise and JPEG compression in the defined order.



The purpose of this approach was to examine how changes in probe-image quality affected face detection, embedding extraction and verification performance while keeping the reference images and decision thresholds unchanged.



## 9. Statistical interpretation and limitations



The comparison results provide a consistent basis for examining differences between the three pipelines. However, the comparisons should not be treated as statistically independent observations.



Some identities and images appear in more than one comparison. For example, a probe image may be compared with multiple reference images, and the same identity may contribute several genuine or impostor comparisons.



Consequently, the total number of comparisons does not represent the same number of independent people or independent image captures.



The reported metrics are descriptive measures of performance on the selected comparison sets. They should be interpreted in the context of the LFW dataset, the identity-level split, the common extraction eligibility rule and the simulated degradation settings.



The evaluation does not establish how the pipelines would perform in every real online-learning environment. The LFW photographs are not actual student webcam captures, and the simulated conditions cannot represent every variation in camera quality, lighting, internet connection or student environment.



The results should therefore be used to compare the tested configurations under the defined experimental conditions rather than to claim guaranteed performance in a live attendance system.



## 10. Evidence and result locations



The main experimental outputs are stored under:



`methodology_preparation/07_threshold_calibration/local_output/`



Important files include:



- `pipeline_A_calibration.json`

- `pipeline_B_calibration.json`

- `pipeline_C_calibration.json`

- `test_evaluation/test_evaluation_summary.json`

- `degraded_test_evaluation/degraded_test_results_consolidated.csv`

- Individual degraded Test prediction CSV files.

- Individual degraded Test summary JSON files.



The common Development and Test comparison files are stored under:



`methodology_preparation/03_dataset_split/`



The corresponding comparison-set validation report is:



`13_pair_validation_report.txt`



The identity split, comparison eligibility and experimental outputs were checked through separate validation procedures. These checks support the consistency and traceability of the recorded evaluation.



## 11. Status



The Development threshold calibration, clean Test evaluation and degraded Test evaluation have been completed.



The three pipelines were evaluated using fixed Development thresholds, and the results were retained without recalibrating thresholds using Test data.



This document records the metric definitions and statistical approach to be used when presenting and interpreting the experimental findings in the dissertation.

