# Number plate reader (YOLO + OCR)

Finds number plates in pictures and videos, follows each one from frame to frame, and reads its text. Everything runs on your own computer by default.

## How it works

1. **Find:** a YOLO model finds the plates in each frame.
2. **Read:** a small model made for number plates reads each one. TrOCR and Tesseract are also included.
3. **Check:** an optional plate format drops impossible reads and corrects look-alikes, such as `O` and `0`.
4. **Follow and vote:** a tracker follows each plate. Every frame votes on the text, and clear reads count more than blurred ones. A text is shown only after three frames have read it, so one blurred frame cannot produce a wrong plate.

## Checked result

Tested on a [street clip](https://commons.wikimedia.org/wiki/File:Road_traffic_%E2%80%93_cobblestone_road.webm) of 1 minute 46 seconds (Barbara Rezar Grilc, CC BY 3.0), using every second frame:

- The plates of four cars were read correctly, compared with a reading by eye.
- Cars with badly blurred plates got no text.
- After a car drove in front of it, the small plate of a parked car showed one wrong letter for about 7 seconds. Then the votes corrected it.

This is one daytime clip that was also used to choose the settings. It is not an accuracy benchmark.

## Setup

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
```

Download the reading model (5 MB, from the [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) project, MIT License):

```bash
curl -L -o models/global_mobile_vit_v2_ocr.onnx https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/global_mobile_vit_v2_ocr.onnx
```

The model that finds plates, `yolov8l-oiv7.pt`, is downloaded to `models/` on the first run. The usual COCO models, such as `yolov8n.pt`, cannot find plates. To use your own plate model, change `model_path` and `classes` in `configs/default.yaml`.

### Other readers

Change `ocr.backend` in `configs/default.yaml`. Both are made for printed text, and read plates less well:

- `trocr`: `pip install transformers sentencepiece`
- `tesseract`: `pip install pytesseract`, and install the [Tesseract program](https://tesseract-ocr.github.io/tessdoc/Installation.html)

## Run

A picture:

```bash
python -m yolo_ocr.cli --config configs/default.yaml image input/car.jpg --output output/car.jpg
```

A video, or a camera by number (for example `video 0`):

```bash
python -m yolo_ocr.cli --config configs/default.yaml video input/traffic.mp4 --output output/traffic.mp4
```

`--stride 2` processes every second frame. The saved video still plays at normal speed.

From Python:

```python
from yolo_ocr.api import run_on_video

for result in run_on_video("traffic.mp4", "configs/default.yaml"):
    for plate in result.predictions:
        print(plate.track_id, plate.text, plate.text_confidence)
```

`confidence` is how sure the plate finder is. `text_confidence` is the share of the votes that the text received.

## Plate format

Set `postprocess.plate_format` when you know the format of the plates:

| Character | Meaning |
| --- | --- |
| `A` | A letter |
| `9` | A digit |
| `*` | Either |
| Anything else | That exact character |

For British plates, use `"AA99 AAA"`. A read such as `A812 CDE` then becomes `AB12 CDE`, because the second character must be a letter. For several formats, use `plate_regex` instead. It only accepts or rejects, and does not correct.

## Main settings

| Setting | Meaning |
| --- | --- |
| `detector.model_path`, `detector.classes` | Plate model, and the class names to keep |
| `detector.conf_threshold` | Lowest score for a plate |
| `detector.image_size` | Picture size the model sees. Larger finds smaller plates, but is slower |
| `detector.roi_from_center` | Look only at the lower part of the picture. Faster, but misses higher plates |
| `ocr.backend` | `plate`, `trocr` or `tesseract` |
| `ocr.padding` | Extra pixels around the plate before reading. `plate` works best with 0, `trocr` with about 4 |
| `ocr.prefer_gpt` | Send plate pictures to an online OpenAI model instead. Off by default |
| `tracker.match_iou_threshold`, `tracker.max_center_distance` | How far a plate may move between frames |
| `tracker.max_size_change` | Keeps a passing car from taking the ID of a parked one |
| `tracker.min_reads` | How many frames must read a text before it is shown |
| `tracker.max_lost_frames` | How long to remember a plate that is hidden |

## Online reading (optional, off by default)

Set `ocr.prefer_gpt: true`, run `pip install openai`, and set `OPENAI_API_KEY`. Plate pictures are then sent to OpenAI. Number plates can be personal data, so check that you may do this.

## Tests

```bash
pip install pytest
pytest
```

The tests need no model and no video.

## Not finished

- The ONNX, TensorRT and PaddleOCR files are placeholders. `scripts/export_onnx.py` can export the model, but the pipeline cannot run the export yet.
- Only Latin letters and digits are read. Arabic letters on Saudi plates are not supported.
- It has not been measured on a public plate dataset, or at night.

## Project layout

```
configs/     settings
scripts/     speed test and ONNX export
tests/       tests
yolo_ocr/    detectors, ocr, pipeline (checks and tracker), utils, cli.py, api.py
```

## Credits

Plate finding uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Reading uses the model of [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) (MIT), [TrOCR](https://huggingface.co/microsoft/trocr-base-printed) or [Tesseract](https://github.com/tesseract-ocr/tesseract). The code of this project has the [MIT License](LICENSE).
