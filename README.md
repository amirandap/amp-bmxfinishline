<div align="center">

# 🏁 Finishline

**Open-source photo-finish timing software for BMX and grassroots bike races, from finish-line photos.**

Upload one photo per participant and get the finish order with times and plate numbers. No photos? Extract them from a video.<br>
No chips, no mats, no cloud. It runs on your laptop.

[Website](https://amirandap.github.io/amp-bmxfinishline/) · [En español](#-en-español)

[![CI](https://github.com/amirandap/amp-bmxfinishline/actions/workflows/ci.yml/badge.svg)](https://github.com/amirandap/amp-bmxfinishline/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![YOLO](https://img.shields.io/badge/detection-YOLOX-111F68)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
![Docker](https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white)

[Quick start](#-quick-start) · [Race day](#-race-day) · [How it works](#-how-it-works) · [API](#-api) · [Development](#-development)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/review-dark.webp">
  <img alt="Finish order board with six riders. Position 2 is open for review, showing the plate close-up and the frame where the rider crosses." src="docs/images/review-light.webp" width="900">
</picture>

</div>

## ✨ What you get

- **Photos in, results out:** one JPEG or PNG per participant, ordered by the time each was taken.
- **Plate numbers suggested:** OCR reads each photo. A number from a single photo is never approved on its own: you confirm it.
- **Extractors, kept apart:** video files and live RTMP/RTSP streams can be turned into candidate photos, with several frames voting on each plate.
- **Fast review:** type the plate, press Enter, and the next participant opens.
- **Full manual control:** reorder, merge duplicates, add a missed participant. Every change is logged.
- **Results out:** CSV or JSON, on the spot.

## 🚀 Quick start

You need Python 3.11+, Node 22 and `make`. FFmpeg is only needed for live streams.

```bash
git clone https://github.com/amirandap/amp-bmxfinishline.git
cd amp-bmxfinishline
make setup    # installs everything and builds the web UI (about 1-2 GB, once)
make run      # http://localhost:8000
```

**No video at hand?** `make demo` creates `data/demo_race.mp4`: four numbered riders, two of them 150 ms apart. Upload it and follow the steps on screen.

<details>
<summary><b>Prefer Docker?</b></summary>

```bash
make docker            # SQLite
make docker-postgres   # PostgreSQL
```

The image includes the detection and OCR models, so it works at a track with no internet. Results stay in `./data`.

- To make the demo clip: `docker compose exec backend python scripts/make_demo_clip.py`
- On Linux, if `id -u` doesn't print `1000`, set `APP_UID` and `APP_GID` in `.env`.
- Docker opens port 8000 to your whole network, and the app has no login. Keep it off networks you don't trust.

</details>

<details>
<summary><b>Use it from a phone or tablet at the track</b></summary>

```bash
make run HOST=0.0.0.0
```

Then open `http://<your-laptop's-IP>:8000` on the same Wi-Fi.

> [!WARNING]
> There is no login. Anyone on that network can see, change and delete races. Use a network you trust, and don't expose it to the internet.

</details>

<details>
<summary><b>NVIDIA GPU</b></summary>

```bash
make setup TORCH_INDEX=https://download.pytorch.org/whl/cu132
.venv/bin/pip uninstall -y onnxruntime
.venv/bin/pip install onnxruntime-gpu
```

The first line speeds up plate reading, the other two rider detection. Pick the index that matches your driver at [pytorch.org](https://pytorch.org/get-started/locally/). CUDA builds haven't been tested in this project yet.

</details>

## 🚴 Race day

1. **Create** the race: *Participants 12 – Final*.
2. **Add photos**, one per participant. Processing starts by itself.
3. **Review** the plates.
4. **Export** the CSV or JSON.

Photos need capture times (EXIF) for real finishing times. Without them the order follows the file names and the times are placeholders.

**Starting from video instead?** Open *Extract them from a video or live stream*, upload the clip, draw the finish line and start processing.

<table>
<tr>
<td width="68%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/calibrate-dark.webp">
  <img alt="Calibration screen: the finish line and track area drawn over a video frame." src="docs/images/calibrate-light.webp">
</picture>
</td>
<td>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/review-phone-dark.webp">
  <img alt="The finish order on a phone." src="docs/images/review-phone-light.webp">
</picture>
</td>
</tr>
<tr>
<td align="center"><sub>Calibrate on a frame of your own video</sub></td>
<td align="center"><sub>Review from your phone</sub></td>
</tr>
</table>

<sub>The screenshots show drawn sample riders and sample results.</sub>

### 🎥 Filming tips

These matter more than any setting:

- **Fix the camera.** Use a tripod. If it moves, calibrate again; the app warns you when it notices.
- **Film from a little height and slightly in front of the line.** From the side, a rider can hide completely behind another one.
- **Film at 60 fps or more**, with a fast shutter so the plates stay sharp.
- **Show at least a second of approach.** That is when the plates face the camera.

## 🧠 How it works

```mermaid
flowchart LR
    P["🖼️ Photos"] --> C["Candidates<br/><i>app/extractors</i>"]
    V["🎥 Video or stream"] -->|detect, track, cross the line| C
    C --> R["Read the plate and store<br/><i>app/core</i>"]
    R --> DB[("SQLite or<br/>PostgreSQL")]
    DB --> UI["🖥️ Web UI"]
```

A candidate is one participant at the line: a time and one or more photos. `app/core` only deals with candidates and doesn't import any extractor to read them.

## ⚙️ Configuration

Defaults are in [`config.yaml`](config.yaml), with comments. To override one, copy [`.env.example`](.env.example) to `.env` or set `FINISHLINE_<SECTION>_<FIELD>`.

| Setting | Default | Change it when |
|---|---|---|
| `crossing.crossing_point` | `bottom_center` | Filming from the side. Use `front_right` if riders move left to right, `front_left` if right to left: it times the front wheel. |
| `crossing.crossing_direction` | `any` | People also walk back across the line. |
| `yolo.model` | `yolox_s` | Live video falls behind (`yolox_tiny` is about twice as fast), or you have a GPU to spare (`yolox_m`, `yolox_l`, `yolox_x`). |
| `yolo.imgsz` | `640` | Riders are small in the picture. `960` takes twice as long, and in our tests it counted some close-up riders twice. |
| `yolo.live_imgsz` | `640` | Live video, and your GPU can keep up with more. |
| `yolo.device` | automatic | You want to force `cpu` or `cuda:0`. |
| `ocr.max_digits` | `3` | Your plates have more digits. Longer numbers are suggested, but always sent to review. |
| `ocr.max_seconds_per_rider` | `15` | Your machine is slow and many plates come back unread. |
| `ocr.confidence_threshold` | `0.55` | You want more (higher) or fewer (lower) plates sent to review. |
| `DATABASE_URL` | SQLite in `data/` | You use PostgreSQL. |

Leave `crossing.cooldown_seconds` at `0`. Any higher value drops riders who finish close together.

## 🔌 API

Everything the UI does goes through the API. Interactive docs: **http://localhost:8000/docs**

Photos:

```bash
API=http://localhost:8000
RACE=$(curl -s --json '{"name": "Participants 12 - Final"}' $API/races | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
FOLDER=$(curl -s -F files=@first.jpg -F files=@second.jpg $API/races/$RACE/photos | python3 -c 'import json,sys; print(json.load(sys.stdin)["path"])')
curl --json "{\"input_type\": \"photos\", \"input\": \"$FOLDER\"}" $API/races/$RACE/process/start
curl $API/races/$RACE/export.csv
```

From video:

```bash
API=http://localhost:8000
RACE=$(curl -s --json '{"name": "Participants 12 - Final"}' $API/races | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')

VIDEO=$(curl -s -F file=@data/demo_race.mp4 $API/races/$RACE/upload | python3 -c 'import json,sys; print(json.load(sys.stdin)["path"])')
curl --json '{"finish_line": [[700,330],[700,719]], "roi_polygon": [[0,210],[1280,210],[1280,720],[0,720]]}' $API/races/$RACE/calibration
curl --json "{\"input_type\": \"file\", \"input\": \"$VIDEO\"}" $API/races/$RACE/process/start

curl $API/races/$RACE/process/status     # wait for "finished"
curl $API/races/$RACE/export.csv
```

<details>
<summary><b>All endpoints</b></summary>

| Method | Path | |
|---|---|---|
| `GET` `POST` | `/races` | List, create |
| `GET` `PATCH` `DELETE` | `/races/{id}` | Read, rename, delete with its files |
| `POST` | `/races/{id}/photos` | Upload candidate photos |
| `POST` | `/races/{id}/upload` | Upload a video |
| `GET` | `/races/{id}/frame?t_ms=0` | One video frame as JPEG |
| `GET` `POST` | `/races/{id}/calibration` | Read, save |
| `POST` | `/races/{id}/calibration/auto-detect` | Suggest a finish line |
| `POST` | `/races/{id}/calibration/reset` | Back to defaults |
| `POST` | `/races/{id}/process/start` · `/stop` | Start, stop |
| `GET` | `/races/{id}/process/status` | Progress |
| `GET` `POST` | `/races/{id}/arrivals` | List, add a missed rider |
| `PATCH` `DELETE` | `/races/{id}/arrivals/{aid}` | Correct, delete |
| `POST` | `/races/{id}/arrivals/reorder` · `/merge` | Change the order, join duplicates |
| `GET` | `/races/{id}/arrivals/{aid}/image` · `/crop` · `/burst` | Evidence frames |
| `GET` `POST` | `/races/{id}/arrivals/{aid}/feedback` | Confirmed-plate references |
| `GET` | `/races/{id}/export.csv` · `/export.json` | Results |
| `GET` | `/races/{id}/audit` | Change log |
| `GET` | `/health` · `/health/ready` | Health checks |
| `WS` | `/races/{id}/ws/log` | Live `status`, `arrival`, `arrivals` and `error` events. `arrival` comes again with the same `id` when the plate is read; `arrivals` means fetch the list again |

</details>

<details>
<summary><b>Live streams</b></summary>

```bash
curl --json '{"input_type": "rtmp", "input": "rtmp://192.168.1.20/live/finish", "options": {"fps": 15}}' \
  $API/races/$RACE/process/start
```

`input` accepts `rtmp`, `rtmps`, `rtsp`, `http`, `https` and `srt` addresses. The size and frame rate are detected when you leave them out. Streaming has only been tested with local sources, not with a real camera, so try your setup before race day.

</details>

## ❓ FAQ

**Can I time a BMX race without transponder chips?** Yes. Finishline builds the finish order, times and plate numbers from finish-line photos, or from video. It isn't certified timing equipment, so check the results against your video.

**Do I need a special photo-finish camera?** No. A phone or any camera works. 60 fps or more gives closer timing and sharper plates.

**Does it work without internet?** The Docker image includes the models, so it runs at a track with no connection.

**Can I use it for road cycling, MTB or running?** It was built for BMX and bike races. Other sports haven't been tested.

## 🇪🇸 En español

**Finishline es un software open source de cronometraje photo-finish para carreras de BMX y ciclismo de base.** A partir de una foto por participante entrega el orden de llegada, los tiempos y los dorsales, sin chips, alfombras ni nube. Las fotos también se pueden extraer de un video. Los dorsales dudosos quedan marcados para revisión humana. Hasta ahora solo se ha probado con clips sintéticos. La interfaz está en inglés; para instalarlo sigue la sección [Quick start](#-quick-start).

## 🛠 Development

```bash
make dev     # API on :8000, UI with live reload on :5173
make test    # backend and UI tests (needs FFmpeg, but no GPU or models)
make lint
make help    # everything else
```

```text
app/
├── api/         HTTP and WebSocket endpoints
├── core/        processing: candidates, plate OCR, arrivals
├── extractors/  photos.py, and video/ (detection, tracking, line crossing)
├── frontend/    web UI (vanilla JS modules, Vite)
└── models/      tables and ranking
migrations/      database schema, applied on startup
scripts/         demo clip, OCR debugging
tests/
LICENSE, NOTICE, THIRD_PARTY_NOTICES.md
demo.html        standalone in-browser demo; needs `make onnx` for the bike filter
```

After changing a table, create a migration with `.venv/bin/alembic revision --autogenerate -m "what changed"` and commit it.

## 📄 License

[Apache License 2.0](LICENSE). You may use, change and sell it, also as part of a closed product, as long as you keep the license and the [notice](NOTICE).

Rider detection uses [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), which is Apache-2.0 as well. The other components and their licenses are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). To take part, see [CONTRIBUTING.md](CONTRIBUTING.md); for security problems, see [SECURITY.md](SECURITY.md).
