"""Test for turning the plate model's output into text."""
import numpy as np

from yolo_ocr.ocr.plate_onnx import _ALPHABET, PlateOnnxOCR


def test_decode_reads_characters_and_ignores_padding():
    slots = np.full((9, len(_ALPHABET)), 0.0)
    for position, char in enumerate("AB12CDE__"):
        slots[position, _ALPHABET.index(char)] = 1.0
    slots[3] *= 0.5  # the model is less sure about the "2"
    result = PlateOnnxOCR._decode(slots)
    assert (result.text, result.confidence) == ("AB12CDE", 0.5)
