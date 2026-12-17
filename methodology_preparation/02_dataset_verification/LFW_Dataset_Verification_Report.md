# LFW Dataset Verification Report

## 1\. Purpose

The purpose of this verification was to confirm the integrity, folder structure, image count, image dimensions and readability of the Labeled Faces in the Wild (LFW) dataset selected for this research.

The verification was conducted using PowerShell, and the outputs were saved as supporting evidence.

## 2\. Dataset Information

|Item|Details|
|-|-|
|Dataset name|Labeled Faces in the Wild (LFW)|
|Dataset version|Original, unaligned LFW|
|Archive filename|lfw.tgz|
|Archive location|D:\\Study\\Applied Research Project\\Final Project\\lfw.tgz|
|Extracted dataset location|D:\\Study\\Applied Research Project\\Final Project\\lfw|
|Image format|JPEG|
|Expected image dimensions|250 × 250 pixels|

## 3\. Archive Integrity Verification

The SHA-256 checksum of the downloaded archive was calculated using PowerShell's Get-FileHash command.

The calculated checksum was compared against the expected reference checksum.

|Item|Result|
|-|-|
|Algorithm|SHA-256|
|Expected checksum|055F7D9C632D7370E6FB4AFC7468D40F970C34A80D4C6F50FFEC63F5A8D536C0|
|Actual checksum|055F7D9C632D7370E6FB4AFC7468D40F970C34A80D4C6F50FFEC63F5A8D536C0|
|Comparison result|PASS|

The calculated checksum matched the expected reference checksum, providing evidence that the downloaded archive was not altered relative to the reference checksum used for verification.

## 4\. Dataset Structure and Image Count

The extracted dataset was inspected using PowerShell to count its identity folders and JPEG images.

|Verification|Result|
|-|-:|
|Identity folders|5,749|
|JPEG images|13,233|

The dataset contains individual folders representing identities, with JPEG images stored within the corresponding identity folders.

## 5\. Image Dimension and Readability Verification

A PowerShell script using the System.Drawing library was used to inspect the dimensions of the JPEG images and identify files that could not be opened.

|Verification|Result|
|-|-:|
|Total images inspected|13,233|
|Images measuring 250 × 250 pixels|13,233|
|Images with other dimensions|0|
|Unreadable images|0|

All inspected images were readable and measured 250 × 250 pixels.

## 6\. Supporting Evidence

The following files contain the outputs generated during the verification process:

|Evidence file|Description|
|-|-|
|01\_archive\_checksum.txt|Calculated SHA-256 checksum of the archive|
|02\_checksum\_comparison.txt|Comparison between expected and actual checksums|
|03\_dataset\_counts.txt|Identity folder and JPEG image counts|
|04\_image\_dimensions.txt|Image dimensions and unreadable-image check|

The verification commands were executed in Windows PowerShell on 13 November 2026.

## 7\. Relevance to This Research

The original, unaligned LFW dataset was selected as the source of face images for evaluating three pretrained face-verification pipelines under simulated home-webcam image conditions.

However, an important limitation must be recognised: LFW images are already cropped face images rather than complete webcam frames. Therefore, the experiments evaluate the effects of simulated image degradation on cropped face images. Although the pipelines include face detection, this dataset does not provide a complete test of face detection performance in real-world webcam scenes, where the camera may capture backgrounds, different face positions, multiple people or no face at all. Conclusions about face detection performance in complete real-world webcam environments will therefore be limited.

## 8\. Conclusion

The original LFW archive and extracted dataset passed the documented verification checks.

The archive SHA-256 checksum matched the expected reference checksum. The extracted dataset contained 5,749 identity folders and 13,233 JPEG images. All 13,233 inspected images measured 250 × 250 pixels, and no unreadable images were identified.

These results establish the basic integrity, structure and readability of the dataset. The next stage involved preparing and validating the identity-level Development and Test split.

**Verification date:** 13 November 2026  
**Verification status:** Completed

