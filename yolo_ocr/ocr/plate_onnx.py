"""Reader made for number plates, running on ONNX Runtime."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import cv2
import numpy as np

from yolo_ocr.config import OCRConfig
from yolo_ocr.ocr.base import OCR, OcrResult

_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
_PAD = "_"
_DOWNLOAD = "https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/global_mobile_vit_v2_ocr.onnx"


@dataclass
class PlateOnnxOCR(OCR):
    """Runs the ``global_mobile_vit_v2`` model of the fast-plate-ocr project (MIT License).

    The model is small and fast enough for a CPU. It reads Latin letters and digits,
    up to nine characters, and returns them without spaces.
    """

    config: OCRConfig

    def __post_init__(self) -> None:
        self._session = None
        self._input_name = ""
        self._size = (140, 70)  # width, height

    def load(self) -> None:
        import onnxruntime as ort

        path = Path(self.config.model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Plate reading model not found: {path}. Download it from {_DOWNLOAD}")
        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        model_input = self._session.get_inputs()[0]
        self._input_name = model_input.name
        self._size = (int(model_input.shape[2]), int(model_input.shape[1]))

    def recognize(self, crops: Sequence[np.ndarray]) -> List[OcrResult]:
        if self._session is None:
            raise RuntimeError("Call load() before running OCR.")
        if not crops:
            return []
        gray = [cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) for crop in crops]
        batch = np.stack([cv2.resize(g, self._size, interpolation=cv2.INTER_LINEAR) for g in gray])[..., None]
        output = self._session.run(None, {self._input_name: batch})[0]
        return [self._decode(slots) for slots in output.reshape(len(crops), -1, len(_ALPHABET))]

    @staticmethod
    def _decode(slots: np.ndarray) -> OcrResult:
        """Turn the per-position probabilities into text and the chance that all of it is right."""

        text = "".join(_ALPHABET[i] for i in slots.argmax(axis=1)).rstrip(_PAD)
        return OcrResult(text=text.replace(_PAD, ""), confidence=float(slots.max(axis=1).prod()))


__all__ = ["PlateOnnxOCR"]
