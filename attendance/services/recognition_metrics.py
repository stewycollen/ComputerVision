"""Face-recognition evaluation metrics for the admin dashboard.

The metrics are computed from enrolled face embeddings using pairwise cosine
comparisons. This is an honest, dataset-driven evaluation: genuine/impostor
pairs are produced from the identity labels that already exist in the local
database. When there is not enough data for a metric, the API returns ``None``
instead of inventing a value.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from django.conf import settings
from django.db.models import Q

from attendance.models import (
    Enrollment,
    EvaluationFace,
    FaceEmbedding,
    RecognitionAttempt,
    Student,
)
from attendance.services.comparison_identity import list_comparison_identities
from attendance.services.image_quality import analyse_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jpe", ".jfif", ".png"}
MAX_EMBEDDINGS = 1500
DEFAULT_DISPLAY_LIMIT = 80


def _round(value, digits: int = 4):
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _percent(numerator: int, denominator: int):
    if not denominator:
        return None
    return round((numerator / denominator) * 100.0, 2)


def _as_iso(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _db_students() -> dict[str, Student]:
    return {s.student_id: s for s in Student.objects.all()}


def _embedding_path(value: str | None) -> Path | None:
    if not value:
        return None
    try:
        return Path(value).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return None


@lru_cache(maxsize=1024)
def _cached_quality(path_str: str, mtime_ns: int) -> dict:
    del mtime_ns  # part of the cache key; invalidates when the file changes
    image = cv2.imread(path_str)
    if image is None:
        return {
            "quality_score": None,
            "quality_label": "Unreadable",
            "sharpness": None,
            "blur_variance": None,
            "brightness": None,
            "contrast": None,
            "width": None,
            "height": None,
            "face_ratio": None,
        }
    return analyse_image(image)


def _quality_for_file(path: Path) -> dict:
    try:
        stat = path.stat()
    except OSError:
        return {}
    try:
        result = _cached_quality(str(path), stat.st_mtime_ns)
    except Exception:
        return {}
    return dict(result)


def _parse_face_box(raw) -> list[int] | None:
    if not raw:
        return None
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
        box = [int(v) for v in list(value)[:4]]
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if len(box) != 4:
        return None
    return box


def _load_embeddings() -> tuple[list[dict], np.ndarray, int]:
    """Load usable embeddings, normalise them, and return rows + matrix."""
    records = list(
        FaceEmbedding.objects.select_related("student")
        .order_by("created_at", "id")[:MAX_EMBEDDINGS]
    )
    parsed: list[dict] = []
    skipped = 0
    for record in records:
        try:
            vector = np.asarray(json.loads(record.embedding or "[]"), dtype=np.float32).ravel()
        except (TypeError, ValueError, json.JSONDecodeError):
            skipped += 1
            continue
        if vector.size == 0 or not np.all(np.isfinite(vector)):
            skipped += 1
            continue
        parsed.append(
            {
                "id": record.id,
                "student_db_id": record.student_id,
                "student_id": record.student.student_id,
                "student_name": record.student.full_name,
                "path": _embedding_path(record.image_path),
                "created_at": record.created_at,
                "model_version": record.model_version,
                "detection_score": record.detection_score,
                "face_box": _parse_face_box(record.face_box),
                "quality_score": record.quality_score,
                "inference_ms": record.inference_ms,
                "embedding": vector,
            }
        )

    if not parsed:
        return [], np.empty((0, 0), dtype=np.float32), skipped

    # Embeddings from different recognisers are not comparable. Keep the most
    # common dimension so a stray/legacy model does not break the whole report.
    counts: dict[int, int] = {}
    for row in parsed:
        counts[row["embedding"].size] = counts.get(row["embedding"].size, 0) + 1
    target_dim = max(counts, key=counts.get)
    compatible = [row for row in parsed if row["embedding"].size == target_dim]
    skipped += len(parsed) - len(compatible)

    matrix = np.stack([row["embedding"] for row in compatible], axis=0)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.clip(norms, 1e-9, None)
    return compatible, matrix.astype(np.float32, copy=False), skipped


def _load_evaluation_embeddings(
    student: Student | None = None,
) -> tuple[list[dict], np.ndarray, int, dict]:
    """Load the external identities used for impostor metrics.

    Global benchmark rows are shared by every student.  A second-identity
    photo uploaded for one student is used only for that student's metrics, so
    the uploaded face never silently becomes another student's evidence.
    """
    queryset = EvaluationFace.objects.all()
    if student is not None:
        queryset = queryset.filter(Q(student__isnull=True) | Q(student=student))
    records = list(queryset)
    parsed: list[dict] = []
    skipped = 0
    for record in records:
        try:
            vector = np.asarray(
                json.loads(record.embedding or "[]"), dtype=np.float32
            ).ravel()
        except (TypeError, ValueError, json.JSONDecodeError):
            skipped += 1
            continue
        if vector.size == 0 or not np.all(np.isfinite(vector)):
            skipped += 1
            continue
        parsed.append(
            {
                "id": -record.id,
                "student_db_id": f"external:{record.label}",
                "student_id": f"external:{record.label}",
                "student_name": record.display_name or record.label,
                "path": _embedding_path(record.image_path),
                "created_at": record.created_at,
                "model_version": record.model_version,
                "detection_score": record.detection_score,
                "face_box": _parse_face_box(record.face_box),
                "quality_score": record.quality_score,
                "inference_ms": record.inference_ms,
                "embedding": vector,
                "external": True,
                "external_label": record.label,
                "external_owner_id": record.student_id,
            }
        )

    owner_rows = [row for row in parsed if row["external_owner_id"] is not None]
    meta = {
        "identities": len({row["external_label"] for row in parsed}),
        "images": len(parsed),
        "labels": sorted({row["external_label"] for row in parsed}),
        "names": sorted({row["student_name"] for row in parsed}),
        "portal_identities": len({row["external_label"] for row in owner_rows}),
        "portal_images": len(owner_rows),
        "source": "evaluation_cohort",
        "description": (
            "External comparison faces used only as different-identity "
            "comparisons. They are not students and never appear in attendance."
        ),
    }
    if not parsed:
        return [], np.empty((0, 0), dtype=np.float32), skipped, meta

    counts: dict[int, int] = {}
    for row in parsed:
        counts[row["embedding"].size] = counts.get(row["embedding"].size, 0) + 1
    target_dim = max(counts, key=counts.get)
    compatible = [row for row in parsed if row["embedding"].size == target_dim]
    skipped += len(parsed) - len(compatible)
    matrix = np.stack([row["embedding"] for row in compatible], axis=0)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.clip(norms, 1e-9, None)
    return compatible, matrix.astype(np.float32, copy=False), skipped, meta


def _augment_with_evaluation(
    rows: list[dict],
    matrix: np.ndarray,
    skipped: int,
    student: Student | None = None,
) -> tuple[list[dict], np.ndarray, int, dict]:
    """Append external identities to the evaluation gallery, never the roster."""
    extra_rows, extra_matrix, extra_skipped, meta = _load_evaluation_embeddings(
        student
    )
    skipped += extra_skipped
    if not extra_rows or extra_matrix.size == 0:
        return rows, matrix, skipped, meta
    if matrix.size and matrix.ndim == 2 and matrix.shape[1] != extra_matrix.shape[1]:
        # A model change can leave older templates in a different vector space.
        compatible = [
            row
            for row in extra_rows
            if row["embedding"].size == matrix.shape[1]
        ]
        if not compatible:
            meta["skipped_dimension_mismatch"] = len(extra_rows)
            return rows, matrix, skipped, meta
        extra_rows = compatible
        extra_matrix = np.stack([row["embedding"] for row in extra_rows], axis=0)
        norms = np.linalg.norm(extra_matrix, axis=1, keepdims=True)
        extra_matrix = extra_matrix / np.clip(norms, 1e-9, None)
        extra_matrix = extra_matrix.astype(np.float32, copy=False)
    if not rows or matrix.size == 0:
        return extra_rows, extra_matrix, skipped, meta
    return (
        rows + extra_rows,
        np.concatenate([matrix, extra_matrix], axis=0),
        skipped,
        meta,
    )


def _rank_auc(genuine: np.ndarray, impostor: np.ndarray) -> float | None:
    """Tie-aware Mann-Whitney ROC-AUC for genuine vs impostor scores."""
    n_genuine = int(genuine.size)
    n_impostor = int(impostor.size)
    if not n_genuine or not n_impostor:
        return None

    scores = np.concatenate([genuine, impostor])
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)

    index = 0
    while index < scores.size:
        end = index + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[index]:
            end += 1
        # Ranks are 1-based; average the tied positions.
        ranks[order[index:end]] = (index + 1 + end) / 2.0
        index = end

    rank_sum = float(ranks[:n_genuine].sum())
    auc = (rank_sum - (n_genuine * (n_genuine + 1)) / 2.0) / (
        n_genuine * n_impostor
    )
    return round(float(np.clip(auc, 0.0, 1.0)) * 100.0, 2)


def _threshold_series(
    genuine: np.ndarray, impostor: np.ndarray, threshold: float, max_points: int = 90
) -> tuple[list[dict], float | None, dict | None]:
    """Return FAR/FRR curve points, EER and the operating point."""
    if genuine.size == 0 or impostor.size == 0:
        return [], None, None

    genuine_sorted = np.sort(genuine)
    impostor_sorted = np.sort(impostor)
    low = float(min(genuine_sorted[0], impostor_sorted[0])) - 1e-4
    high = float(max(genuine_sorted[-1], impostor_sorted[-1])) + 1e-4
    thresholds = np.unique(
        np.concatenate(
            [
                genuine_sorted,
                impostor_sorted,
                np.array([low, high, float(threshold)]),
            ]
        )
    )

    true_accepts = genuine_sorted.size - np.searchsorted(
        genuine_sorted, thresholds, side="left"
    )
    false_accepts = impostor_sorted.size - np.searchsorted(
        impostor_sorted, thresholds, side="left"
    )
    far = false_accepts / max(1, impostor_sorted.size)
    frr = 1.0 - (true_accepts / max(1, genuine_sorted.size))
    diff = far - frr

    # EER: interpolate where the two error curves cross.
    crossing_index = int(np.argmax(diff <= 0))
    if not np.any(diff <= 0):
        crossing_index = len(thresholds) - 1
    if crossing_index <= 0:
        eer = float((far[0] + frr[0]) / 2.0)
        crossing_threshold = float(thresholds[0])
    else:
        previous = crossing_index - 1
        denominator = diff[previous] - diff[crossing_index]
        fraction = diff[previous] / denominator if abs(denominator) > 1e-12 else 0.0
        fraction = max(0.0, min(1.0, fraction))
        eer_far = far[previous] + fraction * (far[crossing_index] - far[previous])
        eer_frr = frr[previous] + fraction * (frr[crossing_index] - frr[previous])
        eer = float((eer_far + eer_frr) / 2.0)
        crossing_threshold = float(
            thresholds[previous]
            + fraction * (thresholds[crossing_index] - thresholds[previous])
        )

    # Downsample the threshold sweep for the chart while keeping useful points.
    if thresholds.size > max_points:
        indices = set(np.linspace(0, thresholds.size - 1, max_points).astype(int))
        indices.add(min(max(crossing_index, 0), thresholds.size - 1))
        nearest_operating = int(np.argmin(np.abs(thresholds - float(threshold))))
        indices.add(nearest_operating)
        keep = sorted(indices)
    else:
        keep = list(range(thresholds.size))

    points = [
        {
            "threshold": _round(thresholds[i]),
            "far": _round(far[i] * 100.0, 2),
            "frr": _round(frr[i] * 100.0, 2),
            "tar": _round((1.0 - frr[i]) * 100.0, 2),
        }
        for i in keep
    ]

    operating_index = int(np.argmin(np.abs(thresholds - float(threshold))))
    operating = {
        "threshold": _round(threshold),
        "far": _round(far[operating_index] * 100.0, 2),
        "frr": _round(frr[operating_index] * 100.0, 2),
        "tar": _round((1.0 - frr[operating_index]) * 100.0, 2),
    }
    return points, round(eer * 100.0, 2), operating


def _roc_points(
    genuine: np.ndarray, impostor: np.ndarray, max_points: int = 90
) -> list[dict]:
    if genuine.size == 0 or impostor.size == 0:
        return []

    genuine_sorted = np.sort(genuine)
    impostor_sorted = np.sort(impostor)
    low = float(min(genuine_sorted[0], impostor_sorted[0])) - 1e-4
    high = float(max(genuine_sorted[-1], impostor_sorted[-1])) + 1e-4
    thresholds = np.unique(
        np.concatenate([genuine_sorted, impostor_sorted, np.array([low, high])])
    )

    true_accepts = genuine_sorted.size - np.searchsorted(
        genuine_sorted, thresholds, side="left"
    )
    false_accepts = impostor_sorted.size - np.searchsorted(
        impostor_sorted, thresholds, side="left"
    )
    tpr = true_accepts / max(1, genuine_sorted.size)
    fpr = false_accepts / max(1, impostor_sorted.size)

    # Display points in ascending FPR order for a conventional ROC curve.
    order = np.argsort(fpr, kind="mergesort")
    fpr = fpr[order]
    tpr = tpr[order]
    if fpr.size > max_points:
        indices = np.unique(
            np.linspace(0, fpr.size - 1, max_points).astype(int)
        )
    else:
        indices = np.arange(fpr.size)
    return [
        {
            "fpr": _round(float(fpr[i]) * 100.0, 2),
            "tpr": _round(float(tpr[i]) * 100.0, 2),
        }
        for i in indices
    ]


def _similarity_stats(values: np.ndarray) -> dict:
    if not values.size:
        return {
            "count": 0,
            "mean": None,
            "min": None,
            "max": None,
            "median": None,
        }
    return {
        "count": int(values.size),
        "mean": _round(float(values.mean())),
        "min": _round(float(values.min())),
        "max": _round(float(values.max())),
        "median": _round(float(np.median(values))),
    }


def _verification_from_scores(
    genuine: np.ndarray,
    impostor: np.ndarray,
    threshold: float,
    *,
    reference_genuine_pairs: int | None = None,
    reference_impostor_pairs: int | None = None,
    portal_genuine_trials: int = 0,
    portal_impostor_trials: int = 0,
) -> dict:
    """Compute verification metrics from explicit genuine/impostor scores.

    A metric is only reported when its class labels exist. For example,
    accuracy and FAR are *not* set to 0 or 100 when no impostor trials exist;
    they are ``None`` because the false-accept event cannot be observed.
    """
    genuine = np.asarray(genuine, dtype=np.float32).ravel()
    impostor = np.asarray(impostor, dtype=np.float32).ravel()
    genuine = genuine[np.isfinite(genuine)]
    impostor = impostor[np.isfinite(impostor)]

    has_genuine = genuine.size > 0
    has_impostor = impostor.size > 0
    has_both = has_genuine and has_impostor

    true_positive = int(np.count_nonzero(genuine >= threshold))
    false_negative = int(genuine.size - true_positive)
    false_positive = int(np.count_nonzero(impostor >= threshold))
    true_negative = int(impostor.size - false_positive)

    total = genuine.size + impostor.size
    predicted_positive = true_positive + false_positive
    precision = (
        _percent(true_positive, predicted_positive)
        if has_both and predicted_positive
        else None
    )
    recall = _percent(true_positive, int(genuine.size)) if has_genuine else None
    accuracy = (
        _percent(true_positive + true_negative, total) if has_both else None
    )
    if precision is None or recall is None or (precision + recall) == 0:
        f1 = None
    else:
        f1 = round(2 * precision * recall / (precision + recall), 2)

    far = _percent(false_positive, int(impostor.size)) if has_impostor else None
    frr = _percent(false_negative, int(genuine.size)) if has_genuine else None
    trr = _percent(true_negative, int(impostor.size)) if has_impostor else None
    tar = recall
    specificity = trr

    if has_both:
        curve, eer, operating = _threshold_series(genuine, impostor, threshold)
        roc_auc = _rank_auc(genuine, impostor)
        roc = _roc_points(genuine, impostor)
    else:
        curve, eer, operating = [], None, None
        roc_auc = None
        roc = []

    genuine_stats = _similarity_stats(genuine)
    impostor_stats = _similarity_stats(impostor)
    genuine_distance = (
        float(np.mean(np.sqrt(np.clip(2.0 - 2.0 * genuine, 0.0, None))))
        if genuine.size
        else None
    )
    impostor_distance = (
        float(np.mean(np.sqrt(np.clip(2.0 - 2.0 * impostor, 0.0, None))))
        if impostor.size
        else None
    )
    genuine_cosine_distance = (
        float(np.mean(1.0 - genuine)) if genuine.size else None
    )
    impostor_cosine_distance = (
        float(np.mean(1.0 - impostor)) if impostor.size else None
    )

    ref_genuine = (
        int(reference_genuine_pairs)
        if reference_genuine_pairs is not None
        else int(genuine.size)
    )
    ref_impostor = (
        int(reference_impostor_pairs)
        if reference_impostor_pairs is not None
        else int(impostor.size)
    )

    return {
        "threshold": _round(threshold),
        # ``genuine_pairs``/``impostor_pairs`` are all scored trials used by
        # the metrics. The reference_* fields break out how many of those
        # trials came from enrolled photos rather than portal attempts.
        "genuine_pairs": int(genuine.size),
        "impostor_pairs": int(impostor.size),
        "reference_genuine_pairs": ref_genuine,
        "reference_impostor_pairs": ref_impostor,
        "portal_genuine_trials": int(portal_genuine_trials),
        "portal_impostor_trials": int(portal_impostor_trials),
        "genuine_trials": int(genuine.size),
        "impostor_trials": int(impostor.size),
        "total_trials": int(total),
        "confusion": {
            "tp": true_positive,
            "tn": true_negative,
            "fp": false_positive,
            "fn": false_negative,
        },
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "far": far,
        "frr": frr,
        "tar": tar,
        "trr": trr,
        "fmr": far,
        "fnmr": frr,
        "specificity": specificity,
        "eer": eer,
        "roc_auc": roc_auc,
        "avg_genuine_similarity": _round(genuine_stats["mean"]),
        "avg_impostor_similarity": _round(impostor_stats["mean"]),
        "similarity_margin": (
            _round(genuine_stats["mean"] - impostor_stats["mean"])
            if has_both
            else None
        ),
        "min_genuine_similarity": genuine_stats["min"],
        "max_genuine_similarity": genuine_stats["max"],
        "median_genuine_similarity": genuine_stats["median"],
        "min_impostor_similarity": impostor_stats["min"],
        "max_impostor_similarity": impostor_stats["max"],
        "median_impostor_similarity": impostor_stats["median"],
        "avg_genuine_distance": _round(genuine_distance),
        "avg_impostor_distance": _round(impostor_distance),
        "avg_genuine_cosine_distance": _round(genuine_cosine_distance),
        "avg_impostor_cosine_distance": _round(impostor_cosine_distance),
        "curve": curve,
        "roc": roc,
        "operating_point": operating,
    }


def _verification_block(
    rows: list[dict], matrix: np.ndarray, threshold: float
) -> dict:
    genuine = np.empty(0, dtype=np.float32)
    impostor = np.empty(0, dtype=np.float32)
    if len(rows) >= 2:
        labels = np.array([row["student_db_id"] for row in rows], dtype=object)
        similarities = np.clip(matrix @ matrix.T, -1.0, 1.0)
        upper = np.triu_indices(len(rows), k=1)
        pair_scores = similarities[upper]
        same_identity = labels[upper[0]] == labels[upper[1]]
        genuine = pair_scores[same_identity]
        impostor = pair_scores[~same_identity]

    return _verification_from_scores(genuine, impostor, threshold)


def _identification_block(rows: list[dict], matrix: np.ndarray) -> dict:
    """Leave-one-out rank-N identification over enrolled students."""
    probes = 0
    rank1 = 0
    rank5 = 0
    skipped_single = 0
    eligible_students: set = set()

    if len(rows) >= 2:
        labels = np.array([row["student_db_id"] for row in rows], dtype=object)
        for index, row in enumerate(rows):
            own_label = row["student_db_id"]
            own_reference_indices = np.where(
                (labels == own_label) & (np.arange(len(rows)) != index)
            )[0]
            if own_reference_indices.size == 0:
                skipped_single += 1
                continue

            similarities = matrix @ matrix[index]
            best_by_student: dict[object, float] = {}
            for gallery_index, label in enumerate(labels):
                if gallery_index == index:
                    continue
                score = float(similarities[gallery_index])
                if label not in best_by_student or score > best_by_student[label]:
                    best_by_student[label] = score

            if own_label not in best_by_student:
                skipped_single += 1
                continue

            own_score = best_by_student[own_label]
            rank = 1 + sum(
                1
                for label, score in best_by_student.items()
                if label != own_label and score > own_score
            )
            probes += 1
            eligible_students.add(own_label)
            if rank <= 1:
                rank1 += 1
            if rank <= 5:
                rank5 += 1

    has_multiple_identities = len({row["student_db_id"] for row in rows}) >= 2
    return {
        "probes": probes,
        "rank1": _percent(rank1, probes) if has_multiple_identities else None,
        "rank5": _percent(rank5, probes) if has_multiple_identities else None,
        "rank1_hits": rank1,
        "rank5_hits": rank5,
        "eligible_students": len(eligible_students),
        "skipped_single_image": skipped_single,
        "method": "Leave-one-out identification; each probe is compared with all "
        "other enrolled images and ranked per student.",
    }


def _per_embedding_matches(
    rows: list[dict], matrix: np.ndarray, threshold: float
) -> dict[int, dict]:
    """Best genuine and impostor match for each enrolled image."""
    result: dict[int, dict] = {}
    if not rows:
        return result

    labels = np.array([row["student_db_id"] for row in rows], dtype=object)
    for index, row in enumerate(rows):
        similarities = matrix @ matrix[index]
        same_mask = labels == row["student_db_id"]
        same_mask[index] = False
        other_mask = ~same_mask
        other_mask[index] = False

        same_index = np.where(same_mask)[0]
        other_index = np.where(other_mask)[0]
        best_same = None
        best_other = None

        if same_index.size:
            candidate = same_index[int(np.argmax(similarities[same_index]))]
            score = float(similarities[candidate])
            best_same = {
                "embedding_id": rows[candidate]["id"],
                "student_id": rows[candidate]["student_id"],
                "student_name": rows[candidate]["student_name"],
                "similarity": _round(score),
                "distance": _round(math.sqrt(max(0.0, 2.0 - 2.0 * score))),
                "cosine_distance": _round(1.0 - score),
                "accepted": score >= threshold,
            }

        if other_index.size:
            candidate = other_index[int(np.argmax(similarities[other_index]))]
            score = float(similarities[candidate])
            best_other = {
                "embedding_id": rows[candidate]["id"],
                "student_id": rows[candidate]["student_id"],
                "student_name": rows[candidate]["student_name"],
                "external": bool(rows[candidate].get("external")),
                "similarity": _round(score),
                "distance": _round(math.sqrt(max(0.0, 2.0 - 2.0 * score))),
                "cosine_distance": _round(1.0 - score),
                "accepted": score >= threshold,
            }

        if best_same is None:
            decision = "insufficient_references"
        elif best_same["accepted"]:
            decision = "genuine_accept"
        else:
            decision = "genuine_reject"

        result[row["id"]] = {
            "nearest_same": best_same,
            "nearest_other": best_other,
            "decision": decision,
            "margin": (
                _round(best_same["similarity"] - best_other["similarity"])
                if best_same and best_other
                else None
            ),
        }
    return result


def _scan_uploads() -> list[dict]:
    root = (Path(settings.DATA_DIR) / "students").resolve()
    if not root.exists():
        return []

    files: list[dict] = []
    for student_dir in sorted(root.iterdir()):
        if not student_dir.is_dir():
            continue
        for path in sorted(student_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            files.append(
                {
                    "path": path.resolve(),
                    "relative": f"students/{student_dir.name}/{path.name}",
                    "folder_student_id": student_dir.name,
                    "file_name": path.name,
                    "file_size": stat.st_size,
                    "modified_ns": stat.st_mtime_ns,
                    "modified_at": datetime.fromtimestamp(
                        stat.st_mtime, tz=timezone.utc
                    ).isoformat(),
                }
            )
    files.sort(key=lambda item: item["modified_ns"], reverse=True)
    return files


def _build_gallery(
    rows: list[dict],
    matches_by_embedding: dict[int, dict],
    threshold: float,
    display_limit: int,
    student_filter: str | None = None,
) -> tuple[list[dict], list[dict], dict]:
    files = _scan_uploads()
    if student_filter:
        files = [
            item
            for item in files
            if item["folder_student_id"] == student_filter
        ]
    students = _db_students()

    embedding_by_path: dict[str, dict] = {}
    for row in rows:
        path = row.get("path")
        if path is None:
            continue
        existing = embedding_by_path.get(str(path))
        if existing is None or (
            row.get("created_at") and existing.get("created_at")
            and row["created_at"] > existing["created_at"]
        ):
            embedding_by_path[str(path)] = row

    scanned: list[dict] = []
    for item in files:
        embedding = embedding_by_path.get(str(item["path"]))
        student = students.get(
            embedding["student_id"]
            if embedding
            else item["folder_student_id"]
        )
        student_id = (
            embedding["student_id"]
            if embedding
            else item["folder_student_id"]
        )
        student_name = (
            embedding["student_name"]
            if embedding
            else (student.full_name if student else "Unregistered student")
        )
        uploaded_at = (
            embedding["created_at"].isoformat()
            if embedding and embedding.get("created_at")
            else item["modified_at"]
        )
        scanned.append(
            {
                "key": item["relative"],
                "student_id": student_id,
                "student_name": student_name,
                "file_name": item["file_name"],
                "relative_path": item["relative"],
                "image_url": f"/admin/face-image?path={quote(item['relative'], safe='')}",
                "file_size": item["file_size"],
                "uploaded_at": uploaded_at,
                "modified_ns": item["modified_ns"],
                "path": str(item["path"]),
                "embedded": embedding is not None,
                "embedding_id": embedding["id"] if embedding else None,
                "model_version": embedding["model_version"] if embedding else None,
                "detection_score": embedding["detection_score"] if embedding else None,
                "face_box": embedding["face_box"] if embedding else None,
                "inference_ms": embedding["inference_ms"] if embedding else None,
                "quality_stored": embedding["quality_score"] if embedding else None,
                "matches": matches_by_embedding.get(embedding["id"]) if embedding else None,
            }
        )

    scanned.sort(key=lambda item: item["modified_ns"], reverse=True)

    displayed: list[dict] = []
    for item in scanned[:display_limit]:
        quality = _quality_for_file(Path(item["path"]))
        width = quality.get("width")
        height = quality.get("height")
        quality_score = quality.get("quality_score")
        if quality_score is None:
            quality_score = item.get("quality_stored")
        face_ratio = quality.get("face_ratio")
        box = item.get("face_box")
        if face_ratio is None and box and width and height:
            try:
                face_ratio = round(
                    max(0.0, min(1.0, (float(box[2]) * float(box[3])) / (width * height))),
                    4,
                )
            except (TypeError, ValueError, IndexError, ZeroDivisionError):
                face_ratio = None
        rendered = {
            "key": item["key"],
            "student_id": item["student_id"],
            "student_name": item["student_name"],
            "file_name": item["file_name"],
            "image_url": item["image_url"],
            "file_size": item["file_size"],
            "uploaded_at": item["uploaded_at"],
            "embedded": item["embedded"],
            "embedding_id": item["embedding_id"],
            "model_version": item["model_version"],
            "detection_score": _round(item["detection_score"]),
            "face_box": item["face_box"],
            "inference_ms": _round(item["inference_ms"], 2),
            "width": width,
            "height": height,
            "quality": {
                "score": _round(quality_score, 1),
                "label": quality.get("quality_label")
                or (
                    "Unknown"
                    if quality_score is None
                    else ("Good" if quality_score >= 65 else "Fair")
                ),
                "sharpness": quality.get("sharpness"),
                "blur_variance": quality.get("blur_variance"),
                "brightness": quality.get("brightness"),
                "contrast": quality.get("contrast"),
                "face_ratio": face_ratio,
            },
            "matches": item["matches"],
            "threshold": _round(threshold),
        }
        displayed.append(rendered)

    # Aggregate per student (all scans are counted, not just the displayed page).
    groups: dict[str, dict] = {}
    for item in scanned:
        group = groups.setdefault(
            item["student_id"],
            {
                "student_id": item["student_id"],
                "full_name": item["student_name"],
                "image_count": 0,
                "embedded_count": 0,
                "latest_image_url": item["image_url"],
                "latest_uploaded_at": item["uploaded_at"],
                "quality_total": 0.0,
                "quality_count": 0,
            },
        )
        group["image_count"] += 1
        if item["embedded"]:
            group["embedded_count"] += 1
        if item["uploaded_at"] > group["latest_uploaded_at"]:
            group["latest_uploaded_at"] = item["uploaded_at"]
            group["latest_image_url"] = item["image_url"]

    # Add quality values from the displayed page, which is where we decode images.
    for item in displayed:
        group = groups.get(item["student_id"])
        score = item["quality"]["score"]
        if group and score is not None:
            group["quality_total"] += float(score)
            group["quality_count"] += 1

    student_groups = []
    for group in groups.values():
        average_quality = (
            round(group["quality_total"] / group["quality_count"], 1)
            if group["quality_count"]
            else None
        )
        student_groups.append(
            {
                "student_id": group["student_id"],
                "full_name": group["full_name"],
                "image_count": group["image_count"],
                "embedded_count": group["embedded_count"],
                "latest_image_url": group["latest_image_url"],
                "latest_uploaded_at": group["latest_uploaded_at"],
                "avg_quality": average_quality,
            }
        )
    student_groups.sort(key=lambda item: item["student_id"])

    meta = {
        "shown": len(displayed),
        "total": len(scanned),
        "embedded_total": sum(1 for item in scanned if item["embedded"]),
        "display_limit": display_limit,
        "truncated": len(scanned) > display_limit,
    }
    return displayed, student_groups, meta


def _parse_score_map(raw) -> dict[str, float]:
    if not raw:
        return {}
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    scores: dict[str, float] = {}
    for code, value in data.items():
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(score):
            scores[str(code)] = score
    return scores


def _attempt_values(attempt: RecognitionAttempt) -> dict:
    """Best own/other scores for one portal attempt, with legacy fallbacks."""
    code = attempt.student.student_id
    scores = _parse_score_map(attempt.scores_by_student)

    own = attempt.own_similarity
    if own is None:
        own = scores.get(code)
    impostor = attempt.impostor_similarity
    if impostor is None:
        other_scores = [value for key, value in scores.items() if key != code]
        impostor = max(other_scores) if other_scores else None

    def _clean(value):
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    return {
        "scores": scores,
        "own": _clean(own),
        "impostor": _clean(impostor),
    }


def _student_reference_arrays(
    rows: list[dict], matrix: np.ndarray, student_code: str
) -> tuple[np.ndarray, np.ndarray]:
    """Genuine pairs inside this student's gallery and impostor pairs outside it."""
    if not rows or matrix.size == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

    labels = np.array([row["student_id"] for row in rows], dtype=object)
    own_indices = np.where(labels == student_code)[0]
    other_indices = np.where(labels != student_code)[0]

    genuine = np.empty(0, dtype=np.float32)
    if own_indices.size >= 2:
        own_matrix = matrix[own_indices]
        own_similarities = np.clip(own_matrix @ own_matrix.T, -1.0, 1.0)
        upper = np.triu_indices(own_indices.size, k=1)
        genuine = own_similarities[upper].astype(np.float32, copy=False)

    impostor = np.empty(0, dtype=np.float32)
    if own_indices.size and other_indices.size:
        cross = np.clip(
            matrix[own_indices] @ matrix[other_indices].T, -1.0, 1.0
        )
        impostor = cross.ravel().astype(np.float32, copy=False)

    return genuine, impostor


def _attempt_role(attempt: RecognitionAttempt) -> str | None:
    """Classify a claimed-identity attempt as a genuine or impostor trial.

    The portal always recognises the logged-in student, so the stored own
    similarity is a genuine trial when the winning identity is that student
    (or when no identity won).  When the pipeline clearly matched *another*
    enrolled identity, the probe is an impostor trial against the claimed
    student instead of being mislabelled as a genuine failure.
    """
    values = _attempt_values(attempt)
    if values["own"] is None:
        return None
    best_code = (
        attempt.best_student.student_id if attempt.best_student else None
    )
    if best_code is not None and best_code != attempt.student.student_id:
        return "impostor"
    return "genuine"


def _student_score_arrays(
    rows: list[dict],
    matrix: np.ndarray,
    student_code: str,
    attempts: list[RecognitionAttempt],
) -> dict:
    ref_genuine, ref_impostor = _student_reference_arrays(
        rows, matrix, student_code
    )
    portal_genuine: list[float] = []
    portal_impostor: list[float] = []
    for attempt in attempts:
        values = _attempt_values(attempt)
        role = _attempt_role(attempt)
        if role == "genuine" and values["own"] is not None:
            portal_genuine.append(float(values["own"]))
        elif role == "impostor" and values["own"] is not None:
            # Own similarity is the cross-identity score for a probe that the
            # pipeline assigned to another enrolled student.
            portal_impostor.append(float(values["own"]))
        if role != "impostor" and values["impostor"] is not None:
            portal_impostor.append(float(values["impostor"]))

    genuine = np.concatenate(
        [
            ref_genuine,
            np.asarray(portal_genuine, dtype=np.float32),
        ]
    )
    impostor = np.concatenate(
        [
            ref_impostor,
            np.asarray(portal_impostor, dtype=np.float32),
        ]
    )
    return {
        "genuine": genuine,
        "impostor": impostor,
        "reference_genuine_pairs": int(ref_genuine.size),
        "reference_impostor_pairs": int(ref_impostor.size),
        "portal_genuine_trials": len(portal_genuine),
        "portal_impostor_trials": len(portal_impostor),
    }


def _student_identification(
    rows: list[dict],
    matrix: np.ndarray,
    student_code: str,
    attempts: list[RecognitionAttempt],
) -> dict:
    """Rank-1/Rank-5 for probes that belong to *this* student only."""
    if not rows or matrix.size == 0:
        return {
            "probes": 0,
            "rank1": None,
            "rank5": None,
            "rank1_hits": 0,
            "rank5_hits": 0,
            "portal_probes": 0,
            "reference_probes": 0,
            "portal_rank1_hits": 0,
            "reference_rank1_hits": 0,
            "identity_count": 0,
            "excluded_single_identity": 0,
            "excluded_single_image": 0,
            "method": "Ranking is calculated from the student's portal probes "
            "and leave-one-out reference probes against every enrolled identity "
            "and external evaluation identity.",
        }

    labels = np.array([row["student_id"] for row in rows], dtype=object)
    identity_count = len(set(labels.tolist()))

    portal_probes = 0
    portal_rank1 = 0
    portal_rank5 = 0
    excluded_single_identity = 0
    for attempt in attempts:
        if _attempt_role(attempt) == "impostor":
            # The probe matched another identity; ranking it against the
            # logged-in student would make the expected label false.
            continue
        values = _attempt_values(attempt)
        scores = values["scores"]
        own_score = values["own"]
        if own_score is None or student_code not in scores:
            continue
        if len(scores) < 2:
            excluded_single_identity += 1
            continue
        rank = 1 + sum(
            1 for code, score in scores.items() if code != student_code and score > own_score
        )
        portal_probes += 1
        if rank <= 1:
            portal_rank1 += 1
        if rank <= 5:
            portal_rank5 += 1

    own_indices = np.where(labels == student_code)[0]
    other_indices = np.where(labels != student_code)[0]
    reference_probes = 0
    reference_rank1 = 0
    reference_rank5 = 0
    excluded_single_image = 0

    if identity_count >= 2:
        for index in own_indices:
            own_references = own_indices[own_indices != index]
            if own_references.size == 0:
                excluded_single_image += 1
                continue
            similarities = matrix @ matrix[index]
            best_by_identity: dict[str, float] = {}
            for candidate_index in np.concatenate([own_references, other_indices]):
                label = str(labels[candidate_index])
                score = float(similarities[candidate_index])
                if label not in best_by_identity or score > best_by_identity[label]:
                    best_by_identity[label] = score
            own_score = best_by_identity.get(student_code)
            if own_score is None:
                excluded_single_image += 1
                continue
            rank = 1 + sum(
                1
                for label, score in best_by_identity.items()
                if label != student_code and score > own_score
            )
            reference_probes += 1
            if rank <= 1:
                reference_rank1 += 1
            if rank <= 5:
                reference_rank5 += 1

    probes = portal_probes + reference_probes
    rank1_hits = portal_rank1 + reference_rank1
    rank5_hits = portal_rank5 + reference_rank5
    return {
        "probes": probes,
        "rank1": _percent(rank1_hits, probes) if probes else None,
        "rank5": _percent(rank5_hits, probes) if probes else None,
        "rank1_hits": rank1_hits,
        "rank5_hits": rank5_hits,
        "portal_probes": portal_probes,
        "reference_probes": reference_probes,
        "portal_rank1_hits": portal_rank1,
        "portal_rank5_hits": portal_rank5,
        "reference_rank1_hits": reference_rank1,
        "reference_rank5_hits": reference_rank5,
        "identity_count": identity_count,
        "excluded_single_identity": excluded_single_identity,
        "excluded_single_image": excluded_single_image,
        "method": "Rank-1/Rank-5 use this student's scored portal probes and "
        "leave-one-out reference probes, ranked against every enrolled identity "
        "and external evaluation identity.",
    }


def _attempt_summary(attempts: list[RecognitionAttempt]) -> dict:
    if not attempts:
        return {
            "total": 0,
            "scored": 0,
            "recognized": 0,
            "already_marked": 0,
            "not_recognized": 0,
            "identity_mismatch": 0,
            "no_face": 0,
            "no_embedding_model": 0,
            "accepted": 0,
            "rejected": 0,
            "attendance_marked": 0,
            "acceptance_rate": None,
            "latest_at": None,
            "latest_status": None,
        }

    counts = {
        "recognized": 0,
        "already_marked": 0,
        "not_recognized": 0,
        "identity_mismatch": 0,
        "no_face": 0,
        "no_embedding_model": 0,
    }
    scored = 0
    attendance_marked = 0
    for attempt in attempts:
        if attempt.status in counts:
            counts[attempt.status] += 1
        values = _attempt_values(attempt)
        if values["own"] is not None:
            scored += 1
        if attempt.attendance_marked:
            attendance_marked += 1

    accepted = counts["recognized"] + counts["already_marked"]
    rejected = counts["not_recognized"] + counts["identity_mismatch"]
    decisions = accepted + rejected
    latest = attempts[0]
    return {
        "total": len(attempts),
        "scored": scored,
        "recognized": counts["recognized"],
        "already_marked": counts["already_marked"],
        "not_recognized": counts["not_recognized"],
        "identity_mismatch": counts["identity_mismatch"],
        "no_face": counts["no_face"],
        "no_embedding_model": counts["no_embedding_model"],
        "accepted": accepted,
        "rejected": rejected,
        "attendance_marked": attendance_marked,
        "acceptance_rate": _percent(accepted, decisions) if decisions else None,
        "latest_at": _as_iso(latest.timestamp),
        "latest_status": latest.status,
    }


def _attempt_rows(attempts: list[RecognitionAttempt], limit: int = 200) -> list[dict]:
    rows = []
    for attempt in attempts[:limit]:
        values = _attempt_values(attempt)
        scores = values["scores"]
        own = values["own"]
        impostor = values["impostor"]
        scores_excluding_own = {
            code: _round(score)
            for code, score in scores.items()
            if code != attempt.student.student_id
        }
        if scores_excluding_own:
            nearest_code, nearest_score = max(
                scores_excluding_own.items(), key=lambda item: item[1] or -1
            )
            nearest_name = (
                attempt.best_student.full_name
                if attempt.best_student
                and attempt.best_student.student_id == nearest_code
                else None
            )
        else:
            nearest_code, nearest_score, nearest_name = None, None, None

        attempt_threshold = (
            float(attempt.threshold)
            if attempt.threshold is not None
            else float(settings.SIMILARITY_THRESHOLD)
        )
        face_area = None
        box = _parse_face_box(attempt.face_box)
        if box and attempt.image_width and attempt.image_height:
            face_area = round(
                (float(box[2]) * float(box[3]))
                / (float(attempt.image_width) * float(attempt.image_height))
                * 100.0,
                2,
            )

        rows.append(
            {
                "id": attempt.id,
                "timestamp": _as_iso(attempt.timestamp),
                "status": attempt.status,
                "source": attempt.source,
                "session_id": attempt.session_id,
                "course_code": (
                    attempt.session.course.course_code
                    if attempt.session and attempt.session.course
                    else None
                ),
                "course_name": (
                    attempt.session.course.course_name
                    if attempt.session and attempt.session.course
                    else None
                ),
                "detected_faces": attempt.detected_faces,
                "threshold": _round(attempt.threshold),
                "own_similarity": _round(own),
                "impostor_similarity": _round(impostor),
                "best_similarity": _round(attempt.best_similarity),
                "best_student_id": (
                    attempt.best_student.student_id
                    if attempt.best_student
                    else None
                ),
                "best_student_name": (
                    attempt.best_student.full_name
                    if attempt.best_student
                    else None
                ),
                "nearest_impostor_id": nearest_code,
                "nearest_impostor_name": nearest_name,
                "nearest_impostor_similarity": nearest_score,
                "score_margin": (
                    _round(own - impostor)
                    if own is not None and impostor is not None
                    else None
                ),
                "threshold_margin": (
                    _round(own - attempt_threshold) if own is not None else None
                ),
                "capture_metadata": bool(
                    attempt.quality_score is not None
                    or attempt.detection_score is not None
                    or attempt.face_box
                ),
                "face_area": face_area,
                "evaluation_role": _attempt_role(attempt),
                "accepted_as_self": attempt.accepted_as_self,
                "attendance_marked": attempt.attendance_marked,
                "detection_score": _round(attempt.detection_score),
                "quality_score": (
                    _round(attempt.quality_score, 1)
                    if attempt.quality_score is not None
                    else None
                ),
                "blur_score": _round(attempt.blur_score, 2),
                "brightness": _round(attempt.brightness, 2),
                "contrast": _round(attempt.contrast, 2),
                "image_width": attempt.image_width,
                "image_height": attempt.image_height,
                "inference_ms": _round(attempt.inference_ms, 2),
                "model_version": attempt.model_version or None,
                "note": attempt.note,
            }
        )
    return rows


def _student_upload_index() -> dict[str, dict]:
    files = _scan_uploads()
    groups: dict[str, dict] = {}
    for item in files:
        image_url = f"/admin/face-image?path={quote(item['relative'], safe='')}"
        group = groups.setdefault(
            item["folder_student_id"],
            {
                "uploaded_images": 0,
                "latest_image_url": image_url,
                "latest_uploaded_at": item["modified_at"],
                "latest_modified_ns": item["modified_ns"],
                "paths": set(),
            },
        )
        group["uploaded_images"] += 1
        group["paths"].add(str(item["path"]))
        if item["modified_ns"] > group["latest_modified_ns"]:
            group["latest_modified_ns"] = item["modified_ns"]
            group["latest_image_url"] = image_url
            group["latest_uploaded_at"] = item["modified_at"]
    return groups


def _build_readiness(
    summary: dict,
    verification: dict,
    identification: dict,
    evaluation_cohort: dict | None = None,
) -> dict:
    references = int(summary.get("reference_embeddings") or 0)
    genuine_trials = int(verification.get("genuine_trials") or 0)
    impostor_trials = int(verification.get("impostor_trials") or 0)
    portal_trials = int(verification.get("portal_genuine_trials") or 0)
    probes = int(identification.get("probes") or 0)
    identities = int(identification.get("identity_count") or 0)
    cohort = evaluation_cohort or {}
    cohort_identities = int(cohort.get("identities") or 0)
    cohort_images = int(cohort.get("images") or 0)

    checks = [
        {
            "key": "reference_photos",
            "label": "Enrolled reference photo",
            "passed": references > 0,
            "detail": f"{references} embedding{'' if references == 1 else 's'}",
        },
        {
            "key": "genuine_trials",
            "label": "Genuine comparisons",
            "passed": genuine_trials > 0,
            "detail": f"{genuine_trials} trial{'' if genuine_trials == 1 else 's'}",
        },
        {
            "key": "impostor_trials",
            "label": "Impostor comparisons",
            "passed": impostor_trials > 0,
            "detail": (
                f"{impostor_trials} trial{'' if impostor_trials == 1 else 's'}"
                + (
                    f" · {cohort_identities} external "
                    f"{'identity' if cohort_identities == 1 else 'identities'}"
                    if cohort_identities
                    else ""
                )
            ),
        },
        {
            "key": "portal_trials",
            "label": "Portal recognition trial",
            "passed": portal_trials > 0,
            "detail": f"{portal_trials} scored attempt{'' if portal_trials == 1 else 's'}",
        },
        {
            "key": "identification",
            "label": "Identification probes",
            "passed": probes > 0 and identities >= 2,
            "detail": f"{probes} probe{'' if probes == 1 else 's'} · {identities} identities",
        },
    ]

    if references == 0:
        state = "no_reference_photos"
        message = (
            "This student has no enrolled face photo yet. Upload a clear "
            "reference photo to begin per-student evaluation."
        )
    elif genuine_trials == 0:
        state = "needs_genuine_data"
        message = (
            "No genuine comparison exists yet. Add a second reference photo "
            "for this student, or make a scored recognition attempt from the "
            "student portal."
        )
    elif impostor_trials == 0:
        state = "needs_impostor_data"
        message = (
            "Genuine scores are available, but no different identity is "
            "available for comparison. Add another student or seed the "
            "external evaluation cohort so FAR, specificity, EER and ROC-AUC "
            "can be computed."
        )
    elif portal_trials == 0:
        state = "limited"
        message = (
            f"Reference-pair metrics are available, including "
            f"{cohort_identities} external evaluation "
            f"{'identity' if cohort_identities == 1 else 'identities'}. "
            "Make a recognition attempt from this student's portal to add live "
            "genuine and impostor trial scores."
        )
    elif genuine_trials < 10 or impostor_trials < 10:
        state = "limited"
        message = (
            f"Metrics are available from {genuine_trials} genuine and "
            f"{impostor_trials} impostor trials, including "
            f"{cohort_identities} external evaluation "
            f"{'identity' if cohort_identities == 1 else 'identities'}. "
            "The sample is small; treat the values as indicative and add more "
            "reference photos or portal attempts for stability."
        )
    else:
        state = "ready"
        message = (
            "Metrics are available from this student's reference photos and "
            "portal recognition attempts, benchmarked against "
            f"{cohort_identities} external evaluation "
            f"{'identity' if cohort_identities == 1 else 'identities'}."
        )

    if state == "limited":
        short_message = (
            f"Limited sample · {genuine_trials} genuine / "
            f"{impostor_trials} impostor trials"
        )
    elif state == "ready":
        short_message = "Evidence sufficient for this student"
    else:
        short_message = message

    return {
        "state": state,
        "message": message,
        "short_message": short_message,
        "ready": state in {"ready", "limited"},
        "metrics_computable": genuine_trials > 0 and impostor_trials > 0,
        "checks": checks,
        "genuine_trials": genuine_trials,
        "impostor_trials": impostor_trials,
        "portal_trials": portal_trials,
        "identification_probes": probes,
        "identity_count": identities,
        "evaluation_identities": cohort_identities,
        "evaluation_images": cohort_images,
    }


_HAAR_CLASSIFIER = None


def _haar_classifier():
    global _HAAR_CLASSIFIER
    if _HAAR_CLASSIFIER is None:
        _HAAR_CLASSIFIER = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _HAAR_CLASSIFIER


@lru_cache(maxsize=512)
def _haar_face_box(path_str: str, mtime_ns: int) -> list[int] | None:
    """Independent frontal-face box used as a detection reference."""
    del mtime_ns
    image = cv2.imread(path_str)
    if image is None:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    boxes = _haar_classifier().detectMultiScale(
        gray, scaleFactor=1.12, minNeighbors=5, minSize=(40, 40)
    )
    if len(boxes) == 0:
        return None
    # Prefer the largest face, matching the recognition engine's choice.
    box = max(boxes, key=lambda item: int(item[2]) * int(item[3]))
    return [int(value) for value in box]


def _iou_xywh(first: list[int], second: list[int]) -> float:
    ax, ay, aw, ah = [float(value) for value in first[:4]]
    bx, by, bw, bh = [float(value) for value in second[:4]]
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def _detection_agreement(student_rows: list[dict]) -> dict:
    """IoU and AP against an independent Haar detector.

    No manual annotation set is bundled with the app, so this is a
    cross-detector agreement score rather than a benchmark against hand-drawn
    boxes.  The two detectors are independent, which still exposes missed or
    badly placed detections.
    """
    samples: list[tuple[float, float, bool]] = []
    for row in student_rows:
        box = row.get("face_box")
        path = row.get("path")
        if not box or path is None or not Path(path).is_file():
            continue
        try:
            stat = Path(path).stat()
        except OSError:
            continue
        haar = _haar_face_box(str(path), stat.st_mtime_ns)
        if not haar:
            continue
        iou = _iou_xywh(box, haar)
        samples.append((float(row.get("detection_score") or 1.0), iou, iou >= 0.5))

    if not samples:
        return {
            "iou": None,
            "map": None,
            "samples": 0,
            "matches": 0,
            "note": "No independent Haar detection was available for these uploads.",
        }

    mean_iou = float(np.mean([sample[1] for sample in samples]))
    truths = len(samples)
    ranked = sorted(samples, key=lambda sample: sample[0], reverse=True)
    true_positive = 0
    false_positive = 0
    previous_recall = 0.0
    average_precision = 0.0
    for _, _, is_match in ranked:
        if is_match:
            true_positive += 1
        else:
            false_positive += 1
        recall = true_positive / truths
        precision = true_positive / max(1, true_positive + false_positive)
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall

    return {
        "iou": round(mean_iou, 4),
        "map": round(average_precision * 100.0, 2),
        "samples": len(samples),
        "matches": true_positive,
        "note": "Cross-detector agreement: InsightFace boxes are compared with "
        "OpenCV Haar boxes; mAP uses IoU 0.5 as the match rule.",
    }


def _student_detection(
    gallery: list[dict],
    gallery_meta: dict,
    student_rows: list[dict],
    attempts: list[RecognitionAttempt],
) -> dict:
    # Image quality is only meaningful for photos that actually yielded a
    # face.  Fall back to every upload when this student has no embeddings,
    # and say which basis was used so the number is not misread.
    quality_sources = [item for item in gallery if item["embedded"]]
    quality_basis = "embedded reference photos"
    if not quality_sources:
        quality_sources = gallery
        quality_basis = "all uploads (no embedded reference photos yet)"
    quality_scores = [
        item["quality"]["score"]
        for item in quality_sources
        if item["quality"].get("score") is not None
    ]
    face_areas = [
        item["quality"]["face_ratio"]
        for item in quality_sources
        if item["quality"].get("face_ratio") is not None
    ]
    detection_scores = [
        item["detection_score"]
        for item in gallery
        if item["detection_score"] is not None
    ]
    if not detection_scores:
        detection_scores = [
            row["detection_score"]
            for row in student_rows
            if row.get("detection_score") is not None
        ]

    attempt_quality = [
        attempt.quality_score
        for attempt in attempts
        if attempt.quality_score is not None
    ]
    attempt_scores = [
        attempt.detection_score
        for attempt in attempts
        if attempt.detection_score is not None
    ]
    attempt_blur = [
        attempt.blur_score for attempt in attempts if attempt.blur_score is not None
    ]
    attempt_brightness = [
        attempt.brightness for attempt in attempts if attempt.brightness is not None
    ]
    attempt_contrast = [
        attempt.contrast for attempt in attempts if attempt.contrast is not None
    ]
    attempt_face_areas: list[float] = []
    for attempt in attempts:
        if attempt.face_box and attempt.image_width and attempt.image_height:
            box = _parse_face_box(attempt.face_box)
            if box:
                attempt_face_areas.append(
                    (float(box[2]) * float(box[3]))
                    / (float(attempt.image_width) * float(attempt.image_height))
                )

    # Legacy attendance rows pre-date frame storage.  Instead of leaving the
    # capture tiles blank, use the student's embedded reference captures and
    # state that basis explicitly.
    has_attempt_capture = bool(attempt_quality or attempt_face_areas)
    if has_attempt_capture:
        capture_basis = "stored portal capture frames"
        capture_quality = attempt_quality
        capture_face_areas = attempt_face_areas
        capture_blur = attempt_blur
        capture_brightness = attempt_brightness
        capture_contrast = attempt_contrast
        capture_detection = attempt_scores
    else:
        capture_basis = "reference photos (legacy portal attempts have no stored frame)"
        capture_quality = quality_scores
        capture_face_areas = face_areas
        capture_blur = [
            item["quality"]["blur_variance"]
            for item in quality_sources
            if item["quality"].get("blur_variance") is not None
        ]
        capture_brightness = [
            item["quality"]["brightness"]
            for item in quality_sources
            if item["quality"].get("brightness") is not None
        ]
        capture_contrast = [
            item["quality"]["contrast"]
            for item in quality_sources
            if item["quality"].get("contrast") is not None
        ]
        capture_detection = detection_scores

    avg_quality = (
        round(float(np.mean(quality_scores)), 1) if quality_scores else None
    )
    avg_detection = (
        round(float(np.mean(detection_scores)), 4) if detection_scores else None
    )
    uploaded = int(gallery_meta.get("total") or 0)
    embedded = int(gallery_meta.get("embedded_total") or 0)
    agreement = _detection_agreement(student_rows)
    return {
        "uploaded_images": uploaded,
        "embedded_uploads": embedded,
        "coverage": _percent(embedded, uploaded),
        "avg_detection_confidence": avg_detection,
        "avg_quality_score": avg_quality,
        "avg_face_area": (
            round(float(np.mean(face_areas)) * 100.0, 2) if face_areas else None
        ),
        "face_area_sample_size": len(face_areas),
        "quality_sample_size": len(quality_scores),
        "quality_sample_basis": quality_basis,
        "quality_sample_truncated": bool(gallery_meta.get("truncated")),
        "quality_buckets": {
            "excellent": sum(1 for score in quality_scores if score >= 80),
            "good": sum(1 for score in quality_scores if 65 <= score < 80),
            "fair": sum(1 for score in quality_scores if 45 <= score < 65),
            "poor": sum(1 for score in quality_scores if score < 45),
        },
        "attempt_capture": {
            "scored_attempts": len(attempt_quality),
            "legacy_attempts": sum(
                1 for attempt in attempts if attempt.quality_score is None
            ),
            "capture_basis": capture_basis,
            "avg_quality_score": (
                round(float(np.mean(capture_quality)), 1)
                if capture_quality
                else None
            ),
            "avg_detection_confidence": (
                round(float(np.mean(capture_detection)), 4)
                if capture_detection
                else None
            ),
            "avg_face_area": (
                round(float(np.mean(capture_face_areas)) * 100.0, 2)
                if capture_face_areas
                else None
            ),
            "avg_blur_variance": (
                round(float(np.mean(capture_blur)), 2) if capture_blur else None
            ),
            "avg_brightness": (
                round(float(np.mean(capture_brightness)), 2)
                if capture_brightness
                else None
            ),
            "avg_contrast": (
                round(float(np.mean(capture_contrast)), 2)
                if capture_contrast
                else None
            ),
        },
        "iou": agreement["iou"],
        "map": agreement["map"],
        "iou_sample_size": agreement["samples"],
        "map_sample_size": agreement["samples"],
        "iou_matches": agreement["matches"],
        "detection_note": agreement["note"],
        "note": agreement["note"],
    }


def _student_system(
    student_rows: list[dict], attempts: list[RecognitionAttempt], threshold: float
) -> dict:
    inference_times = [
        row["inference_ms"]
        for row in student_rows
        if row.get("inference_ms") is not None
    ] + [
        attempt.inference_ms
        for attempt in attempts
        if attempt.inference_ms is not None
    ]
    avg_inference = (
        round(float(np.mean(inference_times)), 2) if inference_times else None
    )
    fps_estimate = (
        round(1000.0 / avg_inference, 2)
        if avg_inference and avg_inference > 0
        else None
    )
    dims = (
        int(student_rows[0]["embedding"].size)
        if student_rows and student_rows[0].get("embedding") is not None
        else None
    )
    return {
        "avg_inference_ms": avg_inference,
        "fps_estimate": fps_estimate,
        "inference_sample_size": len(inference_times),
        "embedding_dimensions": dims,
        "recognition_model": (
            student_rows[0].get("model_version") if student_rows else None
        ),
        "similarity_threshold": _round(threshold),
        "model_size_mb": None,
        "memory_usage_mb": None,
        "cpu_utilization": None,
        "gpu_utilization": None,
        "note": "Inference time is measured during reference uploads and portal "
        "recognitions; FPS is a single-image estimate (1000 / inference ms).",
    }


def _latest_upload_item(
    rows: list[dict], matches_by_embedding: dict[int, dict], threshold: float
) -> dict | None:
    root = (Path(settings.DATA_DIR) / "students").resolve()
    candidates: list[tuple] = []
    for row in rows:
        path = row.get("path")
        if path is None or not Path(path).is_file():
            continue
        try:
            if not Path(path).is_relative_to(root):
                continue
        except ValueError:
            continue
        candidates.append((row.get("created_at"), row))
    if candidates:
        _, row = max(
            candidates,
            key=lambda item: item[0].timestamp() if item[0] else 0.0,
        )
        path = Path(row["path"])
        relative = path.relative_to(root)
        quality = _quality_for_file(path)
        quality_score = row.get("quality_score")
        if quality_score is None:
            quality_score = quality.get("quality_score")
        return {
            "key": "students/" + str(relative).replace("\\", "/"),
            "student_id": row["student_id"],
            "student_name": row["student_name"],
            "file_name": path.name,
            "image_url": f"/admin/face-image?path={quote('students/' + str(relative).replace(chr(92), '/'), safe='')}",
            "uploaded_at": _as_iso(row.get("created_at")),
            "embedded": True,
            "embedding_id": row["id"],
            "model_version": row.get("model_version"),
            "detection_score": _round(row.get("detection_score")),
            "face_box": row.get("face_box"),
            "inference_ms": _round(row.get("inference_ms"), 2),
            "width": quality.get("width") or None,
            "height": quality.get("height") or None,
            "quality": {
                "score": _round(quality_score, 1),
                "label": quality.get("quality_label")
                or ("Good" if (quality_score or 0) >= 65 else "Fair"),
                "sharpness": quality.get("sharpness"),
                "blur_variance": quality.get("blur_variance"),
                "brightness": quality.get("brightness"),
                "contrast": quality.get("contrast"),
                "face_ratio": quality.get("face_ratio"),
            },
            "matches": matches_by_embedding.get(row["id"]),
            "threshold": _round(threshold),
        }

    scans = _scan_uploads()
    if not scans:
        return None
    item = scans[0]
    quality = _quality_for_file(Path(item["path"]))
    students = _db_students()
    student = students.get(item["folder_student_id"])
    return {
        "key": item["relative"],
        "student_id": item["folder_student_id"],
        "student_name": (
            student.full_name if student else "Unregistered upload"
        ),
        "file_name": item["file_name"],
        "image_url": f"/admin/face-image?path={quote(item['relative'], safe='')}",
        "uploaded_at": item["modified_at"],
        "embedded": False,
        "embedding_id": None,
        "model_version": None,
        "detection_score": None,
        "face_box": None,
        "inference_ms": None,
        "width": quality.get("width"),
        "height": quality.get("height"),
        "quality": {
            "score": quality.get("quality_score"),
            "label": quality.get("quality_label") or "Unknown",
            "sharpness": quality.get("sharpness"),
            "blur_variance": quality.get("blur_variance"),
            "brightness": quality.get("brightness"),
            "contrast": quality.get("contrast"),
            "face_ratio": quality.get("face_ratio"),
        },
        "matches": None,
        "threshold": _round(threshold),
    }


def build_student_roster() -> dict:
    """All registered students with per-student readiness and upload status."""
    threshold = float(settings.SIMILARITY_THRESHOLD)
    reference_rows, reference_matrix, skipped = _load_embeddings()
    rows, matrix, _, evaluation_cohort = _augment_with_evaluation(
        reference_rows, reference_matrix, skipped
    )
    matches = _per_embedding_matches(rows, matrix, threshold)
    attempts = list(
        RecognitionAttempt.objects.select_related(
            "student", "best_student", "session__course"
        ).order_by("-timestamp")
    )
    attempts_by_student: dict[int, list[RecognitionAttempt]] = {}
    for attempt in attempts:
        attempts_by_student.setdefault(attempt.student_id, []).append(attempt)

    upload_index = _student_upload_index()
    students = list(Student.objects.all().order_by("student_id"))
    courses_by_student: dict[int, list[dict]] = {}
    for enrollment in Enrollment.objects.select_related("course").all():
        courses_by_student.setdefault(enrollment.student_id, []).append(
            {
                "id": enrollment.course_id,
                "course_code": enrollment.course.course_code,
                "course_name": enrollment.course.course_name,
            }
        )

    status_by_student: dict[int, str] = {}
    payload_students = []
    for student in students:
        if not bool(getattr(student, "is_active", True)):
            continue
        student_eval_rows, student_eval_matrix, _, student_cohort = (
            _augment_with_evaluation(
                reference_rows, reference_matrix, skipped, student=student
            )
        )
        student_rows = [
            row
            for row in reference_rows
            if row["student_id"] == student.student_id
        ]
        student_attempts = attempts_by_student.get(student.id, [])
        arrays = _student_score_arrays(
            student_eval_rows,
            student_eval_matrix,
            student.student_id,
            student_attempts,
        )
        verification = _verification_from_scores(
            arrays["genuine"],
            arrays["impostor"],
            threshold,
            reference_genuine_pairs=arrays["reference_genuine_pairs"],
            reference_impostor_pairs=arrays["reference_impostor_pairs"],
            portal_genuine_trials=arrays["portal_genuine_trials"],
            portal_impostor_trials=arrays["portal_impostor_trials"],
        )
        identification = _student_identification(
            student_eval_rows,
            student_eval_matrix,
            student.student_id,
            student_attempts,
        )
        upload = upload_index.get(student.student_id, {})
        embedding_paths = {
            str(row["path"]) for row in student_rows if row.get("path") is not None
        }
        embedded_uploads = len(
            [path for path in upload.get("paths", set()) if path in embedding_paths]
        )
        summary = {
            "reference_embeddings": len(student_rows),
            "uploaded_images": int(upload.get("uploaded_images") or 0),
            "embedded_uploads": embedded_uploads,
            "portal_attempts": len(student_attempts),
            "scored_attempts": int(verification.get("portal_genuine_trials") or 0),
        }
        readiness = _build_readiness(
            summary, verification, identification, student_cohort
        )
        status_by_student[student.id] = readiness["state"]
        quality_values = [
            row["quality_score"]
            for row in student_rows
            if row.get("quality_score") is not None
        ]
        latest_attempt = student_attempts[0] if student_attempts else None
        item = {
            "id": student.id,
            "student_id": student.student_id,
            "full_name": student.full_name,
            "first_name": student.first_name,
            "last_name": student.last_name,
            "email": student.email,
            "created_at": _as_iso(student.created_at),
            "is_active": bool(getattr(student, "is_active", True)),
            "courses": courses_by_student.get(student.id, []),
            "reference_embeddings": len(student_rows),
            "uploaded_images": summary["uploaded_images"],
            "embedded_uploads": embedded_uploads,
            "latest_image_url": upload.get("latest_image_url"),
            "latest_uploaded_at": upload.get("latest_uploaded_at"),
            "avg_quality": (
                round(float(np.mean(quality_values)), 1)
                if quality_values
                else None
            ),
            "portal_attempts": len(student_attempts),
            "scored_attempts": summary["scored_attempts"],
            "latest_attempt_at": (
                _as_iso(latest_attempt.timestamp) if latest_attempt else None
            ),
            "latest_attempt_status": (
                latest_attempt.status if latest_attempt else None
            ),
            "genuine_trials": int(verification.get("genuine_trials") or 0),
            "impostor_trials": int(verification.get("impostor_trials") or 0),
            "identification_probes": int(identification.get("probes") or 0),
            "readiness": readiness,
            "has_face": len(student_rows) > 0,
        }
        payload_students.append(item)

    with_face = sum(1 for item in payload_students if item["has_face"])
    with_attempts = sum(1 for item in payload_students if item["portal_attempts"])
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "threshold": _round(threshold),
        "students": payload_students,
        "counts": {
            "students": len(payload_students),
            "with_face": with_face,
            "with_portal_attempts": with_attempts,
            "skipped_embeddings": skipped,
            "evaluation_identities": int(evaluation_cohort.get("identities") or 0),
            "evaluation_images": int(evaluation_cohort.get("images") or 0),
        },
        "evaluation_cohort": evaluation_cohort,
        "latest_upload": _latest_upload_item(rows, matches, threshold),
        "model_config": {
            "recognition_model": getattr(settings, "RECOGNITION_MODEL", None),
            "detection_model": getattr(settings, "DETECTION_MODEL", None),
            "similarity_threshold": _round(threshold),
            "min_face_size": getattr(settings, "MIN_FACE_SIZE", None),
            "embedding_dimensions": (
                int(matrix.shape[1]) if matrix.ndim == 2 and matrix.size else None
            ),
        },
    }


def build_student_face_metrics(
    student_code: str, display_limit: int = DEFAULT_DISPLAY_LIMIT
) -> dict | None:
    """Complete evidence and metrics for one student only."""
    student = Student.objects.filter(student_id=student_code).first()
    if student is None:
        return None

    threshold = float(settings.SIMILARITY_THRESHOLD)
    rows, matrix, skipped = _load_embeddings()
    rows, matrix, skipped, evaluation_cohort = _augment_with_evaluation(
        rows, matrix, skipped, student=student
    )
    student_rows = [row for row in rows if row["student_id"] == student.student_id]
    matches = _per_embedding_matches(rows, matrix, threshold)
    gallery, _, gallery_meta = _build_gallery(
        rows,
        matches,
        threshold,
        max(1, min(display_limit, 200)),
        student_filter=student.student_id,
    )
    attempts = list(
        RecognitionAttempt.objects.filter(student=student)
        .select_related("best_student", "session__course")
        .order_by("-timestamp")
    )
    arrays = _student_score_arrays(
        rows, matrix, student.student_id, attempts
    )
    verification = _verification_from_scores(
        arrays["genuine"],
        arrays["impostor"],
        threshold,
        reference_genuine_pairs=arrays["reference_genuine_pairs"],
        reference_impostor_pairs=arrays["reference_impostor_pairs"],
        portal_genuine_trials=arrays["portal_genuine_trials"],
        portal_impostor_trials=arrays["portal_impostor_trials"],
    )
    identification = _student_identification(
        rows, matrix, student.student_id, attempts
    )
    attempt_summary = _attempt_summary(attempts)
    detection = _student_detection(gallery, gallery_meta, student_rows, attempts)
    system = _student_system(student_rows, attempts, threshold)
    courses = [
        {
            "id": enrollment.course_id,
            "course_code": enrollment.course.course_code,
            "course_name": enrollment.course.course_name,
        }
        for enrollment in Enrollment.objects.filter(student=student)
        .select_related("course")
        .order_by("course__course_code")
    ]
    latest_upload = None
    for item in gallery:
        if item["embedded"]:
            latest_upload = item
            break
    if latest_upload is None and gallery:
        latest_upload = gallery[0]

    summary = {
        "reference_embeddings": len(student_rows),
        "uploaded_images": int(gallery_meta.get("total") or 0),
        "embedded_uploads": int(gallery_meta.get("embedded_total") or 0),
        "portal_attempts": len(attempts),
        "scored_attempts": attempt_summary["scored"],
        "skipped_embeddings": skipped,
        "evaluation_identities": int(evaluation_cohort.get("identities") or 0),
        "evaluation_images": int(evaluation_cohort.get("images") or 0),
        "portal_comparison_identities": int(
            evaluation_cohort.get("portal_identities") or 0
        ),
    }
    readiness = _build_readiness(
        summary, verification, identification, evaluation_cohort
    )
    readiness["data_status"] = {
        "state": readiness["state"],
        "message": readiness["message"],
        "ready": readiness["ready"],
        "genuine_pairs": verification.get("genuine_pairs", 0),
        "impostor_pairs": verification.get("impostor_pairs", 0),
        "genuine_trials": verification.get("genuine_trials", 0),
        "impostor_trials": verification.get("impostor_trials", 0),
        "portal_trials": verification.get("portal_genuine_trials", 0),
        "identification_probes": identification.get("probes", 0),
        "evaluation_identities": int(evaluation_cohort.get("identities") or 0),
        "evaluation_images": int(evaluation_cohort.get("images") or 0),
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "threshold": _round(threshold),
        "evaluation_cohort": evaluation_cohort,
        "comparison_identities": list_comparison_identities(
            student, "/admin/comparison-identities/"
        ),
        "student": {
            "id": student.id,
            "student_id": student.student_id,
            "first_name": student.first_name,
            "last_name": student.last_name,
            "full_name": student.full_name,
            "email": student.email,
            "created_at": _as_iso(student.created_at),
            "courses": courses,
        },
        "summary": summary,
        "attempt_summary": attempt_summary,
        "readiness": readiness,
        "data_status": readiness["data_status"],
        "verification": verification,
        "identification": identification,
        "detection": detection,
        "system": system,
        "gallery": gallery,
        "gallery_meta": gallery_meta,
        "latest_upload": latest_upload,
        "attempts": _attempt_rows(attempts),
        "model_config": {
            "recognition_model": (
                student_rows[0].get("model_version") if student_rows else None
            )
            or getattr(settings, "RECOGNITION_MODEL", None),
            "detection_model": getattr(settings, "DETECTION_MODEL", None),
            "similarity_threshold": _round(threshold),
            "min_face_size": getattr(settings, "MIN_FACE_SIZE", None),
            "embedding_dimensions": system.get("embedding_dimensions"),
        },
        "methodology": {
            "genuine": "Genuine trials combine every pair of this student's own "
            "reference embeddings with each scored portal recognition attempt "
            "compared against this student's own templates.",
            "impostor": "Impostor trials combine this student's references "
            "against other students' references and against the external "
            f"evaluation cohort ({evaluation_cohort.get('identities', 0)} "
            "identities), with each scored portal attempt compared against the "
            "best other scored identity.",
            "threshold": "A trial is accepted when cosine similarity is at "
            "least the active threshold. FAR/FRR, accuracy, precision, F1, EER "
            "and ROC-AUC use the genuine and impostor trials shown above.",
            "identification": "Rank-1/Rank-5 use this student's portal and "
            "leave-one-out reference probes, ranked against every enrolled "
            "identity and the external evaluation cohort.",
            "quality": "Image quality is a heuristic 0-100 score from "
            "sharpness, exposure, contrast and resolution. Detection IoU/mAP "
            "compare InsightFace boxes with an independent Haar reference.",
            "cohort": "External evaluation identities are public benchmark "
            "faces kept outside the student roster. They supply impostor "
            "comparisons only and are never used for attendance.",
        },
    }



def build_face_metrics(display_limit: int = DEFAULT_DISPLAY_LIMIT) -> dict:
    threshold = float(settings.SIMILARITY_THRESHOLD)
    rows, matrix, skipped_embeddings = _load_embeddings()
    rows, matrix, skipped_embeddings, evaluation_cohort = _augment_with_evaluation(
        rows, matrix, skipped_embeddings
    )
    verification = _verification_block(rows, matrix, threshold)
    identification = _identification_block(rows, matrix)
    matches = _per_embedding_matches(rows, matrix, threshold)
    gallery, student_groups, gallery_meta = _build_gallery(
        rows, matches, threshold, max(1, min(display_limit, 200))
    )

    uploaded_files = gallery_meta["total"]
    embedded_upload_count = gallery_meta["embedded_total"]

    quality_scores = [
        item["quality"]["score"]
        for item in gallery
        if item["quality"]["score"] is not None
    ]
    detection_scores = [
        item["detection_score"]
        for item in gallery
        if item["detection_score"] is not None
    ]
    inference_times = [
        item["inference_ms"]
        for item in gallery
        if item["inference_ms"] is not None
    ]
    avg_quality = (
        round(float(np.mean(quality_scores)), 1) if quality_scores else None
    )
    avg_detection = (
        round(float(np.mean(detection_scores)), 4) if detection_scores else None
    )
    avg_inference = (
        round(float(np.mean(inference_times)), 2) if inference_times else None
    )
    fps_estimate = (
        round(1000.0 / avg_inference, 2)
        if avg_inference and avg_inference > 0
        else None
    )

    embedded_total = len(rows)
    students_with_faces = len({row["student_db_id"] for row in rows})
    total_students = Student.objects.count()
    genuine_pairs = verification["genuine_pairs"]
    impostor_pairs = verification["impostor_pairs"]
    probes = identification["probes"]

    if not rows:
        state = "no_embeddings"
        message = (
            "No face embeddings are enrolled yet. Upload at least one clear face "
            "photo for two or more students to unlock recognition metrics."
        )
    elif genuine_pairs == 0:
        state = "needs_genuine_pairs"
        message = (
            "Only one photo per student is enrolled. Add at least two photos "
            "for a student so genuine-match metrics (FAR, FRR, EER, ROC-AUC) "
            "can be calculated; add a second student so impostor comparisons "
            "are possible too."
        )
    elif impostor_pairs == 0:
        state = "needs_impostor_pairs"
        message = (
            "Genuine pairs exist, but only one student is enrolled. Add photos "
            "for another student to calculate impostor-match metrics."
        )
    elif probes == 0:
        state = "needs_identification_data"
        message = (
            "Pairwise verification metrics are available, but rank-1/rank-5 "
            "identification needs at least two enrolled students with multiple "
            "photos per student."
        )
    elif genuine_pairs < 10 or impostor_pairs < 10:
        state = "limited"
        message = (
            "Metrics are available but the sample is small. Treat results as "
            "indicative and add more enrolment photos for a stable evaluation."
        )
    else:
        state = "ready"
        message = (
            "Recognition metrics are available. They are calculated from "
            "pairwise comparisons of the currently enrolled embeddings."
        )

    latest_embedded = None
    for item in gallery:
        if not item["embedded"]:
            continue
        if latest_embedded is None or item["uploaded_at"] > latest_embedded["uploaded_at"]:
            latest_embedded = item
    if latest_embedded is None and gallery:
        latest_embedded = gallery[0]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "threshold": _round(threshold),
        "data_status": {
            "state": state,
            "message": message,
            "genuine_pairs": genuine_pairs,
            "impostor_pairs": impostor_pairs,
            "identification_probes": probes,
            "ready": state in {"ready", "limited"},
        },
        "summary": {
            "total_students": total_students,
            "students_with_embeddings": students_with_faces,
            "total_embeddings": embedded_total,
            "uploaded_images": uploaded_files,
            "embedded_uploads": embedded_upload_count,
            "unembedded_uploads": max(0, uploaded_files - embedded_upload_count),
            "skipped_embeddings": skipped_embeddings,
            "genuine_pairs": genuine_pairs,
            "impostor_pairs": impostor_pairs,
        },
        "verification": verification,
        "identification": identification,
        "detection": {
            "uploaded_images": uploaded_files,
            "embedded_uploads": embedded_upload_count,
            "coverage": _percent(embedded_upload_count, uploaded_files),
            "avg_detection_confidence": avg_detection,
            "avg_quality_score": avg_quality,
            "quality_sample_size": len(quality_scores),
            "quality_sample_truncated": gallery_meta["truncated"],
            "quality_buckets": {
                "excellent": sum(1 for score in quality_scores if score >= 80),
                "good": sum(1 for score in quality_scores if 65 <= score < 80),
                "fair": sum(1 for score in quality_scores if 45 <= score < 65),
                "poor": sum(1 for score in quality_scores if score < 45),
            },
            "iou": None,
            "map": None,
            "note": "IoU/AP/mAP require an annotated bounding-box test set. They "
            "are intentionally not estimated from unlabelled uploads.",
        },
        "system": {
            "avg_inference_ms": avg_inference,
            "fps_estimate": fps_estimate,
            "model_size_mb": None,
            "memory_usage_mb": None,
            "cpu_utilization": None,
            "gpu_utilization": None,
            "note": "Inference time is measured when a photo is uploaded; FPS is "
            "a single-image estimate (1000 / inference ms).",
        },
        "gallery": gallery,
        "gallery_meta": gallery_meta,
        "student_groups": student_groups,
        "latest_upload": latest_embedded,
        "model_config": {
            "recognition_model": getattr(settings, "RECOGNITION_MODEL", None),
            "detection_model": getattr(settings, "DETECTION_MODEL", None),
            "similarity_threshold": _round(threshold),
            "min_face_size": getattr(settings, "MIN_FACE_SIZE", None),
            "embedding_dimensions": (
                int(matrix.shape[1]) if matrix.ndim == 2 and matrix.size else None
            ),
        },
    }
