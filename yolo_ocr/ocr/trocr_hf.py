"""Transformer OCR backend using Hugging Face TrOCR."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from yolo_ocr.config import OCRConfig
from yolo_ocr.ocr.base import OCR, OcrResult


@dataclass
class TrOcrHF(OCR):
    """Lazy-loading wrapper around the Hugging Face TrOCR model."""

    config: OCRConfig

    def __post_init__(self) -> None:
        self._processor = None
        self._model = None
        self._device = "cpu"

    def load(self) -> None:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        import torch

        self._processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
        self._model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model.to(self._device)

    def recognize(self, crops: Sequence[np.ndarray]) -> List[OcrResult]:
        if self._processor is None or self._model is None:
            raise RuntimeError("Call load() before running OCR.")
        if not crops:
            return []

        import torch

        results: List[OcrResult] = []
        size = max(1, self.config.batch_size)
        for start in range(0, len(crops), size):
            # OpenCV pictures are BGR, the model expects RGB
            batch = [crop[:, :, ::-1].copy() for crop in crops[start : start + size]]
            pixel_values = self._processor(images=batch, return_tensors="pt").pixel_values.to(self._device)
            with torch.inference_mode():
                output = self._model.generate(
                    pixel_values, num_beams=1, do_sample=False, output_scores=True, return_dict_in_generate=True
                )
            log_probs = self._model.compute_transition_scores(output.sequences, output.scores, normalize_logits=True)
            log_probs = log_probs.masked_fill(~torch.isfinite(log_probs), 0.0)
            confidences = log_probs.sum(dim=1).exp().tolist()  # chance that the whole text is right
            texts = self._processor.batch_decode(output.sequences, skip_special_tokens=True)
            results += [OcrResult(text=t.strip().upper(), confidence=float(c)) for t, c in zip(texts, confidences)]
        return results


__all__ = ["TrOcrHF"]
