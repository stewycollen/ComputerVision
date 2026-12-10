# Investigation of Face Detection and Recognition Methods for Classroom Attendance

## 1. Scope and Method
This review investigates recent and foundational methods for **face detection** and **face recognition** to select an appropriate pipeline for an automated classroom attendance system. Sources were selected from top computer vision venues (CVPR/ICCV/TPAMI/IJCV) and recent peer-reviewed journals/surveys (2023–2025), plus NIST benchmarking reports for operational reliability. The goal is not only accuracy, but suitability for classroom conditions: multiple faces, varying distance/pose, uneven lighting, occlusion, and real-time constraints.

## 2. Face Detection Methods

| Method | Type | Key idea | Strengths | Limitations | Classroom suitability |
|---|---|---|---|---|---|
| Viola-Jones / Haar Cascade (Viola & Jones, 2004, IJCV) | Classical ML | Haar-like features + AdaBoost cascade | Very fast on CPU, simple | Weak on pose/lighting variation, misses side faces | Low (baseline only) |
| HOG + SVM (Dalal-Triggs style applied to faces) | Classical ML | Gradient-orientation descriptors | Simple, interpretable | Limited robustness in cluttered scenes | Low |
| Faster R-CNN face detectors (Jiang & Learned-Miller, 2017, TPAMI) | Two-stage CNN | Region proposals + classification | Accurate | Slower, heavier | Medium (offline) |
| SSD-based face detectors | One-stage CNN | Single-shot multi-box detection | Fast | Needs face-specific tuning; small-face recall varies | Medium |
| MTCNN (Zhang et al., 2016, IEEE SPL) | Multi-task CNN | 3-stage cascade (P-Net/R-Net/O-Net) + landmarks | Good detection+alignment, widely available | Can struggle with many small/distant faces; speed drops with many faces | Medium-High |
| YOLO-face variants (YOLOv5/8-face etc., recent community/journal adaptations) | One-stage CNN | Real-time unified detection | Very fast, good for video | Performance depends on training/data; landmark quality varies by variant | High |
| RetinaFace (Deng et al., 2020, CVPR) | Single-shot multi-level CNN | Feature pyramids + multi-task loss (box, landmarks, mesh/points) | Strong on small/occluded/posed faces; built-in 5-point landmarks for alignment | Heavier than Haar/MTCNN | **High (recommended)** |

**Evidence/notes:** WIDER FACE (Yang et al., 2016, CVPR) established hard detection benchmarks with scale/pose/occlusion variation similar to classrooms. RetinaFace (CVPR 2020) reports state-of-the-art performance on WIDER FACE and provides landmarks crucial for alignment before recognition. Recent reviews (Amirgaliyev et al., 2025; Haq et al., 2025) confirm deep single-shot detectors dominate accuracy/robustness.

## 3. Face Recognition Methods

| Method | Type | Key idea | Strengths | Limitations | Classroom suitability |
|---|---|---|---|---|---|
| Eigenfaces (PCA) | Classical | Project faces into low-dim subspace | Simple baseline | Sensitive to lighting/pose | Low |
| Fisherfaces (LDA) | Classical | Class-discriminative subspace | Better than PCA for classes | Still brittle in unconstrained settings | Low |
| LBPH (Ahonen et al., 2006, TPAMI) | Handcrafted | Local binary pattern histograms | Lightweight, easy | Lower accuracy than deep embeddings | Low-Medium (fallback) |
| DeepFace (Taigman et al., 2014, CVPR) | Deep CNN | Deep features + alignment | Landmark deep approach | Heavy; older | Historical baseline |
| FaceNet (Schroff et al., 2015, CVPR) | Deep embedding | Triplet loss, 128-D embedding | Compact embeddings, easy cosine/Euclidean matching | Needs good threshold calibration | High |
| SphereFace (Liu et al., 2017, CVPR) | Angular margin | Multiplicative angular margin | Improved discrimination | Training stability issues | High |
| CosFace (Wang et al., 2018, CVPR) | Margin loss | Cosine margin | Stable, strong | Superseded slightly by ArcFace/AdaFace in many setups | High |
| ArcFace (Deng et al., 2019, CVPR) | Angular margin | Additive angular margin on hypersphere | Highly discriminative embeddings; strong LFW/MegaFace results; widely deployed | Threshold must be calibrated per dataset; fixed margin treats all samples alike | **High (recommended primary)** |
| MagFace (Meng et al., 2021, CVPR) | Quality-aware | Magnitude encodes quality + recognition | Quality-aware embeddings | More complex | High (optional) |
| AdaFace (Kim et al., 2022, CVPR) | Quality-adaptive | Adaptive margin based on image quality | Better on mixed-quality/unconstrained images | Needs careful evaluation | **High (recommended comparison)** |

**Evidence/notes:** ArcFace (CVPR 2019) is a standard baseline with strong discriminative power. AdaFace (CVPR 2022) adapts margins by feature norm (quality proxy), which is relevant for classroom cameras where faces vary in blur/resolution. NIST FRVT/FRTE (Grother et al., 2019/2022) shows real-world performance varies by image quality and demographics; therefore systems must calibrate thresholds and report FAR/FRR, not just accuracy. Recent surveys (Wang & Deng, 2021; Nemavhola et al., 2025; Zhalgas et al., 2025) confirm margin-based deep embeddings as the dominant approach.

## 4. Classroom Attendance Systems (Applied Literature)
Recent applied studies (Alniemi & Mahmood, 2023; Ahmad et al., 2024; Horn Boe et al., 2024; Patel et al., 2025; Procedia/IEEE classroom systems 2023-2024) show the common pattern: camera capture -> face detection -> embedding recognition -> database logging -> dashboard. Reported gaps include: limited evaluation under real classroom conditions, small datasets, no unknown-class handling, duplicate marking, and privacy handling. This project addresses these by (1) comparing detectors/recognizers, (2) using session-separated evaluation, (3) applying confidence threshold + multi-frame confirmation + duplicate-prevention constraint, and (4) consent/audit controls.

## 5. Selected Methods and Justification

### Selected pipeline (primary)
- **Detection + alignment:** RetinaFace (via InsightFace) - robust multi-face detection and 5-point landmarks for alignment.
- **Recognition:** ArcFace embeddings (via InsightFace) - discriminative, efficient cosine-similarity matching.
- **Comparison model:** AdaFace (or ArcFace alternative pack) evaluated on the same test set to justify selection.
- **Fallback (lightweight demo):** OpenCV Haar cascade + LBPH - only for environments where deep models cannot run; not the research-grade choice.

### Why this combination
1. **Classroom fit:** multiple students at varying distances/poses -> RetinaFace multi-scale detection.
2. **Identity reliability:** ArcFace angular margin yields separable embeddings; cosine thresholding supports open-set rejection ("unknown").
3. **Practicality:** pretrained InsightFace models avoid training from scratch; focus shifts to data collection, calibration, and integration.
4. **Evaluability:** enables controlled experiments (MTCNN vs RetinaFace; ArcFace vs AdaFace/FaceNet) with FAR/FRR/accuracy/latency.

## 6. Evaluation Plan
- **Detection:** precision, recall, mAP (on captured classroom frames / WIDER FACE subset).
- **Recognition:** accuracy, FAR, FRR, confusion matrix; separate enrolment vs test sessions; include unknown persons.
- **System:** end-to-end latency (detect->recognize->record), throughput (faces/sec), duplicate-attendance rate.
- **Conditions:** normal light, low light, distance, angle, occlusion, multiple faces.

## 7. Key References (selected)
1. Viola & Jones (2004) IJCV - Haar cascade detection.
2. Zhang et al. (2016) IEEE SPL - MTCNN.
3. Yang et al. (2016) CVPR - WIDER FACE.
4. Deng et al. (2020) CVPR - RetinaFace.
5. Taigman et al. (2014) CVPR - DeepFace.
6. Schroff et al. (2015) CVPR - FaceNet.
7. Ahonen et al. (2006) TPAMI - LBPH.
8. Deng et al. (2019) CVPR - ArcFace.
9. Wang et al. (2018) CVPR - CosFace.
10. Kim et al. (2022) CVPR - AdaFace.
11. Meng et al. (2021) CVPR - MagFace.
12. Wang & Deng (2021) Neurocomputing - deep face recognition survey.
13. Grother et al. (2019/2022) NIST FRVT/FRTE - benchmarking/demographics.
14. Amirgaliyev et al. (2025), Nemavhola et al. (2025), Zhalgas et al. (2025) - recent surveys.
15. Alniemi & Mahmood (2023), Ahmad et al. (2024), Horn Boe et al. (2024), Patel et al. (2025) - classroom attendance applications.

(Full 30-reference list is maintained in the project proposal document; metadata should be verified in EndNote/DOI before submission.)
