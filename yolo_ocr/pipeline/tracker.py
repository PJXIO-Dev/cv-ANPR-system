"""Follows plates across frames and lets every frame vote on the text."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from yolo_ocr.config import TrackerConfig
from yolo_ocr.pipeline import postprocess
from yolo_ocr.pipeline.postprocess import PlatePrediction

BBox = tuple[float, float, float, float]


def _center(bbox: BBox) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2


def _shift(bbox: BBox, dx: float, dy: float) -> BBox:
    return (bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy)


@dataclass
class _TrackState:
    track_id: int
    bbox: BBox
    class_name: str
    last_confidence: float
    votes: Dict[str, float] = field(default_factory=dict)  # text -> sum of reading confidences
    reads: Dict[str, int] = field(default_factory=dict)  # text -> number of frames
    best_confidence: Dict[str, float] = field(default_factory=dict)  # text -> best detector confidence
    velocity: tuple[float, float] = (0.0, 0.0)  # pixels per frame
    lost_frames: int = 0

    @property
    def best_text(self) -> str:
        return max(self.votes, key=self.votes.get) if self.votes else ""

    @property
    def predicted_bbox(self) -> BBox:
        """Where the plate should be now, if it kept its speed since it was last seen."""

        steps = self.lost_frames + 1
        return _shift(self.bbox, self.velocity[0] * steps, self.velocity[1] * steps)


class PlateTracker:
    """Associates detections across frames and reports the text with the most votes.

    One clear but wrong frame cannot decide the result: each frame adds its reading
    confidence to the text it read, and the text with the highest sum wins.
    """

    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self._tracks: Dict[int, _TrackState] = {}
        self._next_id = 1

    def reset(self) -> None:
        """Remove all active tracks."""

        self._tracks.clear()
        self._next_id = 1

    def _same_size(self, prediction: PlatePrediction, track: _TrackState) -> bool:
        """A plate does not suddenly grow or shrink. This keeps a passing car from taking the ID of a parked one."""

        new, old = prediction.bbox[2] - prediction.bbox[0], track.bbox[2] - track.bbox[0]
        return max(new, old) <= self.config.max_size_change * max(min(new, old), 1e-6)

    def _match(self, predictions: List[PlatePrediction]) -> Dict[int, _TrackState]:
        """Pair predictions with tracks, best pairs first: by overlap, then by distance."""

        by_overlap: list[tuple[float, int, _TrackState]] = []
        by_distance: list[tuple[float, int, _TrackState]] = []
        for index, prediction in enumerate(predictions):
            px, py = _center(prediction.bbox)
            limit = self.config.max_center_distance * (prediction.bbox[2] - prediction.bbox[0])
            for track in self._tracks.values():
                if not self._same_size(prediction, track):
                    continue
                overlap = postprocess.iou(prediction.bbox, track.predicted_bbox)
                if overlap >= self.config.match_iou_threshold:
                    by_overlap.append((overlap, index, track))
                tx, ty = _center(track.predicted_bbox)
                distance = ((px - tx) ** 2 + (py - ty) ** 2) ** 0.5
                if distance <= limit:
                    by_distance.append((distance, index, track))

        pairs: Dict[int, _TrackState] = {}
        taken: set[int] = set()
        by_overlap.sort(key=lambda item: -item[0])
        by_distance.sort(key=lambda item: item[0])
        for _, index, track in by_overlap + by_distance:
            if index not in pairs and track.track_id not in taken:
                pairs[index] = track
                taken.add(track.track_id)
        return pairs

    def _create_track(self, prediction: PlatePrediction) -> _TrackState:
        track = _TrackState(
            track_id=self._next_id,
            bbox=prediction.bbox,
            class_name=prediction.class_name,
            last_confidence=prediction.confidence,
        )
        self._tracks[track.track_id] = track
        self._next_id += 1
        return track

    @staticmethod
    def _observe(track: _TrackState, prediction: PlatePrediction, is_new: bool) -> None:
        """Update position, speed and votes with one new detection."""

        if not is_new:
            steps = track.lost_frames + 1
            old, new = _center(track.bbox), _center(prediction.bbox)
            track.velocity = tuple(0.5 * v + 0.5 * (n - o) / steps for v, n, o in zip(track.velocity, new, old))
        track.bbox = prediction.bbox
        track.last_confidence = prediction.confidence
        track.lost_frames = 0
        if prediction.text:
            text = prediction.text
            track.votes[text] = track.votes.get(text, 0.0) + prediction.text_confidence
            track.reads[text] = track.reads.get(text, 0) + 1
            track.best_confidence[text] = max(track.best_confidence.get(text, 0.0), prediction.confidence)

    def _confirmed_text(self, track: _TrackState) -> str:
        """The winning text, or an empty text until enough frames have read it."""

        text = track.best_text
        return text if track.reads.get(text, 0) >= self.config.min_reads else ""

    def _report(self, track: _TrackState, bbox: BBox) -> PlatePrediction:
        text = self._confirmed_text(track)
        total = sum(track.votes.values())
        return PlatePrediction(
            bbox=bbox,
            confidence=track.best_confidence[text] if text else track.last_confidence,
            class_name=track.class_name,
            text=text,
            track_id=track.track_id,
            text_confidence=track.votes[text] / total if text and total > 0 else 0.0,
        )

    def update(self, predictions: List[PlatePrediction]) -> List[PlatePrediction]:
        """Update active tracks and return tracked predictions for this frame.

        In the result, ``text_confidence`` is the share of the votes the text received.
        """

        outputs: List[PlatePrediction] = []
        matched_ids: set[int] = set()
        # Skip extremely low-confidence detections entirely.
        predictions = [p for p in predictions if p.confidence >= self.config.min_init_confidence]
        pairs = self._match(predictions)

        for index, prediction in enumerate(predictions):
            track = pairs.get(index)
            is_new = track is None
            if track is None:
                track = self._create_track(prediction)
            self._observe(track, prediction, is_new)
            matched_ids.add(track.track_id)
            outputs.append(self._report(track, track.bbox))

        for track_id, track in list(self._tracks.items()):
            if track_id in matched_ids:
                continue
            track.lost_frames += 1
            if track.lost_frames > self.config.max_lost_frames:
                del self._tracks[track_id]
            elif self._confirmed_text(track):
                dx, dy = (v * track.lost_frames for v in track.velocity)
                outputs.append(self._report(track, _shift(track.bbox, dx, dy)))

        return outputs


__all__ = ["PlateTracker"]
