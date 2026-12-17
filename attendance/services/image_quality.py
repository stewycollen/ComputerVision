"""Lightweight, explainable image-quality measurements for face uploads.

The score is a heuristic intended for monitoring enrolment quality, not a
calibrated biometric quality metric. It combines sharpness, exposure,
contrast and resolution into a 0-100 score.
"""
from __future__ import annotations

import math
from typing import Iterable

import cv2
import numpy as np


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _quality_label(score: float) -> str:
    if score >= 80:
        return "Excellent"
    if score >= 65:
        return "Good"
    if score >= 45:
        return "Fair"
    return "Poor"


def _box_values(box: Iterable | None) -> tuple[float, float, float, float] | None:
    if not box:
        return None
    try:
        x, y, w, h = (float(v) for v in list(box)[:4])
    except (TypeError, ValueError):
        return None
    return x, y, w, h


def analyse_image(image: np.ndarray, box=None) -> dict:
    """Return quality measurements for a BGR image.

    ``box`` is an optional ``(x, y, w, h)`` face bounding box used to estimate
    the face area relative to the full image.
    """
    if image is None or getattr(image, "size", 0) == 0:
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

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Downscale before the Laplacian to keep the analysis fast for large photos.
    if max(gray.shape[:2]) > 720:
        scale = 720.0 / max(gray.shape[:2])
        gray_small = cv2.resize(
            gray,
            (max(1, int(gray.shape[1] * scale)), max(1, int(gray.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        gray_small = gray

    blur_variance = float(cv2.Laplacian(gray_small, cv2.CV_64F).var())
    brightness = float(gray_small.mean())
    contrast = float(gray_small.std())

    sharpness = _clamp(math.log1p(max(0.0, blur_variance)) / math.log1p(500.0))
    exposure = _clamp(1.0 - abs(brightness - 127.5) / 127.5)
    contrast_score = _clamp(contrast / 55.0)
    resolution_score = _clamp(min(width, height) / 720.0)

    quality = (
        0.42 * sharpness
        + 0.26 * exposure
        + 0.20 * contrast_score
        + 0.12 * resolution_score
    )
    quality_score = round(_clamp(quality) * 100.0, 1)

    face_ratio = None
    coords = _box_values(box)
    if coords and width and height:
        _, _, box_w, box_h = coords
        face_ratio = round(_clamp((box_w * box_h) / (width * height)), 4)

    return {
        "quality_score": quality_score,
        "quality_label": _quality_label(quality_score),
        "sharpness": round(sharpness * 100.0, 1),
        "blur_variance": round(blur_variance, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "width": int(width),
        "height": int(height),
        "face_ratio": face_ratio,
    }
