# Third-party software

Finishline is licensed under the [Apache License 2.0](LICENSE). It builds on the projects below, each under its own license. None of their code, apart from the font, is stored in this repository: `make setup` and the Dockerfile download it.

| Project | Used for | License |
|---|---|---|
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Megvii) | Network and weights that find riders and bicycles. Downloaded as published; the app changes only the declared input size, in memory. | Apache-2.0 |
| [ONNX](https://github.com/onnx/onnx), [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Running the network | Apache-2.0, MIT |
| [EasyOCR](https://github.com/JaidedAI/EasyOCR) | Reading plates; downloads its own weights | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch), torchvision | Needed by EasyOCR | BSD-3-Clause and others |
| [python-bidi](https://github.com/MeirKriheli/python-bidi) | Needed by EasyOCR, unmodified | LGPL-3.0 |
| [OpenCV](https://github.com/opencv/opencv), NumPy, SciPy | Images and numbers | Apache-2.0, BSD-3-Clause |
| [Pillow](https://github.com/python-pillow/Pillow) | Capture time of photos | MIT-CMU |
| FastAPI, Uvicorn, Pydantic, SQLAlchemy, Alembic | API and database | MIT, BSD-3-Clause |
| [psycopg](https://github.com/psycopg/psycopg) | PostgreSQL only, unmodified | LGPL-3.0 |
| [Barlow Condensed](https://github.com/jpt/barlow) | Font of the web UI | [OFL-1.1](app/frontend/public/barlow-font-license.txt) |
| [FFmpeg](https://ffmpeg.org) | Separate program, started for live streams | LGPL or GPL, depending on the build |

`demo.html` also loads [Tesseract.js](https://github.com/naptha/tesseract.js) (Apache-2.0) and ONNX Runtime Web (MIT) from a CDN.

The tracker in `app/extractors/video/tracking.py` is our own code. It follows the method published as [ByteTrack](https://arxiv.org/abs/2110.06864) (Zhang et al., ECCV 2022).

## If you distribute a Docker image

An image contains all of the above plus Debian packages, FFmpeg among them in a GPL build. Building and running it yourself needs nothing more. If you give the image to others, you also pass on those programs and have to meet their terms, which for GPL and LGPL parts includes offering their source code.

## Adding a dependency

Finishline must stay usable under Apache-2.0, so don't add packages or model weights under the AGPL, the GPL, or a "non-commercial" license. Loading such a package only when it is installed doesn't avoid its terms. CI runs `scripts/check_licenses.py`, which catches packages but not model weights.
