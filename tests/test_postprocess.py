"""Tests for cleaning and checking the text of a plate."""
import pytest

from yolo_ocr.config import PostprocessConfig
from yolo_ocr.detectors.base import Detection
from yolo_ocr.ocr.base import OcrResult
from yolo_ocr.pipeline.postprocess import fit_to_format, merge


@pytest.mark.parametrize(
    "text, plate_format, expected",
    [
        ("AB12 CDE", "AA99 AAA", "AB12 CDE"),
        ("AB12CDE", "AA99 AAA", "AB12 CDE"),  # missing space
        ("A812 CDE", "AA99 AAA", "AB12 CDE"),  # 8 where a letter belongs
        ("ABIZ C0E", "AA99 AAA", "AB12 COE"),  # look-alikes in both directions
        ("AB12 CD", "AA99 AAA", ""),  # too short
        ("ABXY CDE", "AA99 AAA", ""),  # letters that look like no digit
        ("GB 7", "GB *", "GB 7"),  # fixed characters and a wildcard
        ("FR 7", "GB *", ""),
    ],
)
def test_fit_to_format(text, plate_format, expected):
    assert fit_to_format(text, plate_format) == expected


def test_merge_applies_the_format_and_keeps_the_reading_confidence():
    detection = Detection(bbox=(0, 0, 10, 5), confidence=0.4, class_id=0, class_name="plate")
    config = PostprocessConfig(plate_format="AA99 AAA")
    good, bad = merge([detection, detection], [OcrResult("ab12-cde", 0.9), OcrResult("HELLO", 0.8)], config)
    assert (good.text, good.confidence, good.text_confidence) == ("AB12 CDE", 0.4, 0.9)
    assert bad.text == ""
