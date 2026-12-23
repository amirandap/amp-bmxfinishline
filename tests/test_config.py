"""Config file, .env and environment overrides."""

from __future__ import annotations

import os

import pytest
from pydantic import ValidationError

from app.config import AppConfig, load_config, load_dotenv


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith("FINISHLINE_") or key == "DATABASE_URL":
            monkeypatch.delenv(key)


@pytest.fixture
def load(tmp_path):
    def _load(text=""):
        path = tmp_path / "config.yaml"
        path.write_text(text)
        return load_config(path)
    return _load


def test_repo_config_is_valid_and_has_every_section():
    import yaml
    with open(os.path.join(os.path.dirname(__file__), "..", "config.yaml")) as f:
        raw = yaml.safe_load(f)
    assert raw.keys() == AppConfig.model_fields.keys()
    for section, values in raw.items():
        assert values.keys() <= AppConfig.model_fields[section].annotation.model_fields.keys()
    cfg = AppConfig(**raw)
    assert cfg.crossing.cooldown_seconds == 0
    assert cfg.tracker.new_track_thresh <= cfg.yolo.confidence


def test_defaults(load):
    cfg = load()
    assert cfg.crossing.cooldown_seconds == 0.0
    assert cfg.crossing.dedup_overlap == 0.5
    assert cfg.ocr.engine == "easyocr"
    assert (cfg.rtmp.width, cfg.rtmp.height, cfg.rtmp.fps) == (1920, 1080, 30.0)
    assert cfg.upload.max_mb == 4096 and ".mov" in cfg.upload.extensions


@pytest.mark.parametrize("text", [
    "ocr: {engine: easyorc}",
    "tracker: {type: bytetracker}",
    "crossing: {crossing_direction: left}",
    "crossing: {crossing_point: bottom}",
    "burst: {frames_before: -1}",
])
def test_typos_fail_loudly(load, text):
    with pytest.raises(ValidationError):
        load(text)


def test_unknown_setting_is_reported(load, caplog):
    load("crossing: {cooldown: 3}\nocrr: {engine: x}")
    assert "crossing.cooldown" in caplog.text and "ocrr" in caplog.text


def test_empty_section(load):
    assert load("ocr:\n  # engine: easyocr\n").ocr.engine == "easyocr"


def test_env_overrides(load, monkeypatch):
    monkeypatch.setenv("FINISHLINE_YOLO_MODEL", "yolov8s.pt")
    monkeypatch.setenv("FINISHLINE_OUTPUT_BASE_DIR", "/elsewhere")
    monkeypatch.setenv("FINISHLINE_CROSSING_LINE_MARGIN", "0.1")
    monkeypatch.setenv("FINISHLINE_OCR_ENGINE", "tesseract")
    cfg = load("ocr: {engine: paddleocr}")
    assert cfg.yolo.model == "yolov8s.pt"
    assert cfg.output.base_dir == "/elsewhere"
    assert cfg.crossing.line_margin == 0.1
    assert cfg.ocr.engine == "tesseract"


@pytest.mark.parametrize("value", ["1.0,1.5", "[1.0, 1.5]", " 1.0 , 1.5 "])
def test_env_lists(load, monkeypatch, value):
    monkeypatch.setenv("FINISHLINE_OCR_EXTRA_SCALES", value)
    monkeypatch.setenv("FINISHLINE_UPLOAD_EXTENSIONS", ".mp4,.mov")
    cfg = load()
    assert cfg.ocr.extra_scales == [1.0, 1.5]
    assert cfg.upload.extensions == [".mp4", ".mov"]


def test_blank_env_values_mean_not_set(load, monkeypatch):
    monkeypatch.setenv("FINISHLINE_YOLO_CONFIDENCE", "")
    assert load().yolo.confidence == 0.40


def test_variables_of_other_parts_of_the_app_are_not_config(load, monkeypatch):
    from app import config
    monkeypatch.setenv("FINISHLINE_CONFIG", "x.yaml")
    monkeypatch.setenv("FINISHLINE_CORS_ORIGINS", "http://a")
    assert config._env_overrides() == {}


def test_config_path_from_env(tmp_path, monkeypatch):
    (tmp_path / "other.yaml").write_text("ocr: {max_digits: 4}")
    monkeypatch.setenv("FINISHLINE_CONFIG", str(tmp_path / "other.yaml"))
    assert load_config().ocr.max_digits == 4


def test_database_url_shortcut(load, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite:///x.db")
    assert load().database.url == "sqlite:///x.db"


def test_dotenv(tmp_path, monkeypatch):
    for key in ("DOT_A", "DOT_B", "DOT_C", "DOT_D", "DOT_SET"):
        monkeypatch.setenv(key, "placeholder")  # so that monkeypatch restores them
        if key != "DOT_SET":
            monkeypatch.delenv(key)
    monkeypatch.setenv("DOT_SET", "from shell")
    path = tmp_path / ".env"
    path.write_text(
        "# comment\n\nDOT_A=plain\nexport DOT_B='with # hash'\nDOT_C=value  # note\n"
        'DOT_D="a=b"\nDOT_SET=from file\nnot a setting\n'
    )
    load_dotenv(path)
    assert [os.environ[k] for k in ("DOT_A", "DOT_B", "DOT_C", "DOT_D", "DOT_SET")] == [
        "plain", "with # hash", "value", "a=b", "from shell",
    ]
    load_dotenv(tmp_path / "missing")
