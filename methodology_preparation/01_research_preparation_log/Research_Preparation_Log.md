# Research Preparation Log

**Project title:** Design and Evaluation of a Web-Based Facial Recognition System for Student Attendance Management in Online Learning Environments

**Programme:** MSc Artificial Intelligence  
**Institution:** Dublin Business School

## 1. Purpose

This document records the preparation, methodological decisions, technical procedures and supporting evidence developed for Chapter 3 – Methodology.

The purpose is to maintain a transparent and reproducible record of the research process, including dataset preparation, pipeline selection, image degradation, threshold calibration, experimental evaluation and artefact development.

## 2. Research Preparation Activities

| Step | Activity | Status | Evidence location | Outcome |
|---|---|---|---|---|
| 1 | Research preparation log and folder structure | Completed | `methodology_preparation/01_research_preparation_log` | Preparation structure established. |
| 2 | Original LFW dataset verification | Completed | `methodology_preparation/02_dataset_verification` | Dataset archive, image counts, dimensions and readability verified. |
| 3 | Identity-level dataset split and comparison-pair preparation | Completed | `methodology_preparation/03_dataset_split` | Development and Test identities separated; genuine and impostor pairs generated and validated. |
| 4 | Face-verification pipeline selection and validation | Completed | `methodology_preparation/04_pipeline_selection` and `06_pipeline_validation` | Three pipeline configurations selected and technically tested. |
| 5 | Controlled image degradation | Completed | `methodology_preparation/05_image_degradation` | Eighteen degradation conditions generated and image integrity verified. |
| 6 | Embedding extraction and audit | Completed | Local experimental outputs under `methodology_preparation/07_threshold_calibration/local_output` | Clean and degraded image extraction records and embeddings generated and checked. |
| 7 | Development threshold calibration | Completed | Local experimental outputs under `methodology_preparation/07_threshold_calibration/local_output` | Separate thresholds calibrated using Development data. |
| 8 | Clean and degraded Test evaluation | Completed | Local experimental outputs under `methodology_preparation/07_threshold_calibration/local_output` | Clean Test and eighteen degraded-condition evaluations completed. |
| 9 | Experimental validation and result review | Completed | `methodology_preparation/06_pipeline_validation` and `09_metrics_and_statistics`, together with local experimental outputs | Experimental datasets, comparison sets, embedding audits, threshold calibration, evaluation summaries and metric definitions reviewed and documented. Final interpretation and presentation of results will be completed during dissertation writing. |
| 10 | Web-based attendance artefact design, implementation and testing | Completed | `app.py`, `database.py`, `src/web`, `src/models`, `templates` and `static` | Web-based attendance prototype implemented and functionally tested, including student registration, attendance verification, administrative functions and security controls. |
| 11 | Final methodological review and Chapter 3 preparation | Pending | `methodology_preparation/10_methodology_decisions` and dissertation documentation | Final review of experimental evidence, artefact implementation, methodological decisions and consistency with the dissertation chapters remains to be completed. |

## 3. Research Integrity

- Original LFW images are retained unchanged.
- Development and Test identities are separated at identity level.
- Development data are used for threshold calibration, while Test data are reserved for final evaluation.
- Test results are not used to adjust thresholds or model configurations.
- The same fixed comparison sets and evaluation rules are applied across the three pipelines.
- Important parameters, software versions, random seeds and experimental outputs are recorded where available.
- Experimental results are retained and reported honestly, including unsuccessful detections and limitations.
- The study uses simulated image degradation rather than claiming to reproduce every real home-webcam condition.
- Privacy, data protection and the limitations of biometric verification are considered in the attendance artefact design.

## 4. Completed Dataset and Comparison Preparation

**Date:** 16 November 2026  
**Random seed:** 20261116

A fixed set of genuine and impostor comparison pairs was generated using the identity-level Development and Test split.

One genuine comparison was created for each selected genuine probe by pairing it with the corresponding identity's enrolment image. Five distinct impostor reference identities were randomly selected for each of the 8,952 impostor probes, using references from the same data split and excluding the probe's own identity.

**Results:**

- Genuine comparisons: 4,883
- Impostor comparisons: 44,760
- Total comparisons: 49,643
- Impostor references per probe: 5

**Validation:** Passed. No identity or split errors, missing image paths, duplicate comparison keys, incorrect impostor comparison counts or repeated reference identities per probe were detected.

**Output files:**

- `10_genuine_pairs.csv`
- `11_impostor_pairs.csv`
- `12_all_comparison_pairs.csv`
- `13_pair_validation_report.txt`

The same fixed comparison lists were used across all three face-verification pipelines. Original LFW images remained unchanged.

## 5. Outstanding Work

The experimental evaluation and web-based attendance artefact implementation and testing have been completed.

The remaining work includes the final review of the methodological documentation, preparation of Chapter 3, and presentation and critical discussion of the experimental findings in the dissertation. The artefact design and implementation will also be documented in Chapter 4, followed by the presentation of results in Chapter 5 and the conclusions in Chapter 6.
