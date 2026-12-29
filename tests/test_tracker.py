"""Tests for following plates and voting on their text."""
from yolo_ocr.config import TrackerConfig
from yolo_ocr.pipeline.postprocess import PlatePrediction
from yolo_ocr.pipeline.tracker import PlateTracker


def plate(x, text="", confidence=0.5, text_confidence=0.9, y=0, width=100):
    return PlatePrediction((x, y, x + width, y + 25), confidence, "plate", text, text_confidence=text_confidence)


def test_most_votes_win_over_one_confident_detection():
    # the earlier version kept the text of the frame with the highest detector confidence
    tracker = PlateTracker(TrackerConfig(min_reads=2))
    tracker.update([plate(0, "TST 815", confidence=0.99)])
    for _ in range(3):
        result = tracker.update([plate(0, "TEST 805", confidence=0.4)])[0]
    assert result.text == "TEST 805"
    assert result.track_id == 1


def test_unsure_reads_count_less():
    tracker = PlateTracker(TrackerConfig(min_reads=2))
    for text, sure in (("BLUR", 0.1), ("BLUR", 0.1), ("BLUR", 0.1), ("CLEAR", 0.9), ("CLEAR", 0.9)):
        result = tracker.update([plate(0, text, text_confidence=sure)])[0]
    assert result.text == "CLEAR"


def test_fast_plate_keeps_its_id():
    tracker = PlateTracker(TrackerConfig(min_reads=2))
    ids = {tracker.update([plate(x, "AB12 CDE")])[0].track_id for x in range(0, 900, 90)}
    assert ids == {1}


def test_plate_keeps_its_id_after_a_gap():
    tracker = PlateTracker(TrackerConfig(min_reads=2))
    for x in (0, 40, 80, 120):
        tracker.update([plate(x, "AB12 CDE")])
    for _ in range(4):
        hidden = tracker.update([])[0]
    assert hidden.bbox[0] > 200  # the label moves on with the car while the plate is hidden
    assert tracker.update([plate(320, "")])[0].track_id == 1


def test_two_plates_never_share_a_track():
    tracker = PlateTracker(TrackerConfig(min_reads=2))
    tracker.update([plate(0, "ONE")])
    result = tracker.update([plate(0, "ONE"), plate(20, "TWO")])
    assert len({p.track_id for p in result}) == 2


def test_lost_plate_is_forgotten():
    tracker = PlateTracker(TrackerConfig(max_lost_frames=2, min_reads=1))
    tracker.update([plate(0, "AB12 CDE")])
    assert [len(tracker.update([])) for _ in range(3)] == [1, 1, 0]


def test_one_read_is_not_enough_in_a_video():
    tracker = PlateTracker(TrackerConfig(min_reads=2))
    assert tracker.update([plate(0, "GUESS 1")])[0].text == ""
    assert tracker.update([]) == []  # an unconfirmed guess leaves no label behind
    assert tracker.update([plate(0, "GUESS 1")])[0].text == "GUESS 1"
    assert PlateTracker(TrackerConfig(min_reads=1)).update([plate(0, "ONE")])[0].text == "ONE"


def test_passing_car_does_not_take_the_id_of_a_parked_car():
    tracker = PlateTracker(TrackerConfig(min_reads=2))
    for _ in range(5):
        tracker.update([plate(300, "PARK 001", width=65)])
    passing = tracker.update([plate(260, "DEMO 172", width=150)])
    assert [p.track_id for p in passing if p.bbox[0] == 260] == [2]
    after = tracker.update([plate(300, "PARK 001", width=65), plate(330, "DEMO 172", width=150)])
    assert {(p.track_id, p.text) for p in after} == {(1, "PARK 001"), (2, "DEMO 172")}
