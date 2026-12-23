"""Schema upgrades: new databases, current ones, and those made before Alembic."""

from __future__ import annotations

import datetime
import logging
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from app.models import Base, init_db, make_engine
from app.models.tables import Arrival, BibFeedback, Race

ROOT = Path(__file__).resolve().parents[1]

# What create_all produced in the first release: no gallery_confidence, no bib_feedback
_OLD_SCHEMA = """
CREATE TABLE races (
    id VARCHAR(12) NOT NULL, name VARCHAR(256) NOT NULL, created_at DATETIME,
    roi_polygon JSON, finish_line JSON, reading_zone JSON, PRIMARY KEY (id)
);
CREATE TABLE arrivals (
    id VARCHAR(12) NOT NULL, race_id VARCHAR(12) NOT NULL, track_id INTEGER,
    timestamp_ms FLOAT NOT NULL, bib VARCHAR(8), confidence FLOAT, candidates JSON,
    status VARCHAR(20), auto_position INTEGER, manual_position INTEGER,
    crossing_frame_path TEXT, burst_dir TEXT, merged_into VARCHAR(12),
    PRIMARY KEY (id), FOREIGN KEY(race_id) REFERENCES races (id)
);
CREATE TABLE audit_logs (
    id INTEGER NOT NULL, race_id VARCHAR(12) NOT NULL, arrival_id VARCHAR(12),
    action VARCHAR(64) NOT NULL, detail JSON, created_at DATETIME,
    PRIMARY KEY (id), FOREIGN KEY(race_id) REFERENCES races (id)
);
INSERT INTO races VALUES ('r1', 'Old race', '2025-05-04 09:30:00.123456',
    '[[0, 0], [10, 0], [10, 10]]', '[[5, 0], [5, 10]]', 'null');
INSERT INTO arrivals VALUES ('a1', 'r1', 7, 1234.5, '42', 0.9, '[{"bib": "42", "score": 0.9}]',
    'AUTO_OK', 1, NULL, NULL, NULL, NULL);
INSERT INTO audit_logs VALUES (1, 'r1', 'a1', 'patch_arrival', '{"bib_new": "42"}', '2025-05-04 09:31:00.000000');
"""


@pytest.fixture
def engine(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path}/db.sqlite")
    yield engine
    engine.dispose()


def _run_old_sql(engine, sql: str) -> None:
    with sqlite3.connect(engine.url.database) as con:
        con.executescript(sql)
    con.close()


def _schema_diff(engine) -> list:
    with engine.connect() as con:
        context = MigrationContext.configure(con, opts={"compare_type": True})
        return compare_metadata(context, Base.metadata)


def _revision(engine) -> str:
    with engine.connect() as con:
        return con.execute(text("SELECT version_num FROM alembic_version")).scalar_one()


def test_fresh_database_matches_models(engine):
    init_db(engine)
    assert _schema_diff(engine) == []
    assert _revision(engine) == "0002"


def test_running_again_changes_nothing(engine):
    init_db(engine)
    with Session(engine) as db:
        db.add(Race(id="r1", name="Kept", video_path="/v.mp4"))
        db.commit()
    init_db(engine)
    assert _revision(engine) == "0002"
    with Session(engine) as db:
        assert db.get(Race, "r1").video_path == "/v.mp4"


def test_adopts_first_release_database_with_its_rows(engine):
    _run_old_sql(engine, _OLD_SCHEMA)
    init_db(engine)

    assert _schema_diff(engine) == []
    with Session(engine) as db:
        race = db.get(Race, "r1")
        assert race.created_at == datetime.datetime(2025, 5, 4, 9, 30, 0, 123456)
        assert race.finish_line == [[5, 0], [5, 10]]
        assert race.video_path is None
        arrival = db.get(Arrival, "a1")
        assert (arrival.bib, arrival.timestamp_ms, arrival.gallery_confidence) == ("42", 1234.5, None)
        assert race.audit_logs[0].detail == {"bib_new": "42"}
        # The table that didn't exist is usable
        db.add(BibFeedback(race_id="r1", arrival_id="a1", bib="42"))
        db.commit()


def test_adopts_second_release_database(engine):
    """That release had both gallery_confidence and bib_feedback, still without Alembic."""
    _run_old_sql(engine, _OLD_SCHEMA + """
        ALTER TABLE arrivals ADD COLUMN gallery_confidence FLOAT;
        CREATE TABLE bib_feedback (
            id VARCHAR(12) NOT NULL, race_id VARCHAR(12) NOT NULL, arrival_id VARCHAR(12),
            bib VARCHAR(8) NOT NULL, crop_path TEXT, feature_vector JSON, confirmed_at DATETIME,
            PRIMARY KEY (id), FOREIGN KEY(race_id) REFERENCES races (id)
        );
        CREATE INDEX ix_bib_feedback_bib ON bib_feedback (bib);
        INSERT INTO bib_feedback VALUES ('f1', 'r1', 'a1', '42', NULL, '[0.5]', NULL);
    """)
    init_db(engine)
    assert _schema_diff(engine) == []
    with Session(engine) as db:
        assert db.get(BibFeedback, "f1").feature_vector == [0.5]


def test_recovers_from_an_interrupted_upgrade(engine):
    _run_old_sql(engine, _OLD_SCHEMA + "ALTER TABLE races ADD COLUMN video_path TEXT;")
    init_db(engine)
    assert _schema_diff(engine) == []


def test_marks_rows_people_already_edited(engine):
    """Otherwise the first reset after the upgrade deletes their corrections."""
    row = "INSERT INTO arrivals VALUES ('{}', 'r1', 7, 1.0, '4', 0.9, NULL, '{}', 1, NULL, NULL, NULL, NULL);"
    _run_old_sql(engine, _OLD_SCHEMA + row.format("ok", "MANUAL_OK") + row.format("no", "NEEDS_REVIEW") + row.format("kept", "NEEDS_REVIEW")
                 + "INSERT INTO audit_logs VALUES (2, 'r1', 'kept', 'merge', NULL, NULL);"
                 + "INSERT INTO audit_logs VALUES (3, 'r1', NULL, 'reorder', NULL, NULL);")
    init_db(engine)
    with Session(engine) as db:
        # a1 was AUTO_OK but has a patch_arrival audit row
        assert {a.id: a.edited for a in db.query(Arrival)} == {"a1": True, "ok": True, "no": False, "kept": True}


def test_downgrade_keeps_rows(engine):
    from alembic import command
    from alembic.config import Config

    init_db(engine)
    with Session(engine) as db:
        db.add(Race(id="r1", name="Kept", video_path="/v.mp4", calibration_size=[10, 10]))
        db.flush()
        db.add(Arrival(id="a1", race_id="r1", timestamp_ms=1, edited=True))
        db.add(BibFeedback(race_id="r1", arrival_id="a1", bib="4"))
        db.commit()
    cfg = Config()
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    with engine.begin() as con:
        cfg.attributes["connection"] = con
        command.downgrade(cfg, "0001")
    assert _revision(engine) == "0001"
    assert "video_path" not in {c["name"] for c in inspect(engine).get_columns("races")}

    init_db(engine)
    assert _schema_diff(engine) == []
    with Session(engine) as db:
        assert (db.get(Race, "r1").name, db.get(Arrival, "a1").edited) == ("Kept", False)
        assert db.query(BibFeedback).count() == 1


def test_downgrade_and_back(engine):
    from alembic import command
    from alembic.config import Config

    init_db(engine)
    cfg = Config()
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    with engine.begin() as con:
        cfg.attributes["connection"] = con
        command.downgrade(cfg, "base")
    assert inspect(engine).get_table_names() == ["alembic_version"]
    init_db(engine)
    assert _schema_diff(engine) == []


def test_upgrade_leaves_app_logging_alone(engine):
    root = logging.getLogger()
    app_logger = logging.getLogger("app.some_module")
    before = (root.level, list(root.handlers))
    init_db(engine)
    assert (root.level, list(root.handlers)) == before
    assert not app_logger.disabled


def test_init_db_works_from_another_cwd(engine, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_db(engine)
    assert _revision(engine) == "0002"


def test_alembic_command_line_uses_the_app_url(tmp_path, monkeypatch):
    """`alembic upgrade head` and `alembic check` from any folder."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/cli.sqlite")
    for args in (["upgrade", "head"], ["check"]):
        done = subprocess.run(
            [sys.executable, "-m", "alembic", "-c", str(ROOT / "alembic.ini"), *args],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert done.returncode == 0, done.stderr
    assert (tmp_path / "cli.sqlite").exists()


def test_offline_sql_has_the_whole_schema(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite:///unused.sqlite")
    done = subprocess.run(
        [sys.executable, "-m", "alembic", "-c", str(ROOT / "alembic.ini"), "upgrade", "head", "--sql"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr
    for expected in ("CREATE TABLE bib_feedback", "ADD COLUMN video_path", "ADD COLUMN bbox"):
        assert expected in done.stdout


@pytest.mark.parametrize("installed, driver", [("psycopg2", "psycopg2"), ("psycopg", "psycopg")])
def test_plain_postgres_url_uses_the_installed_driver(monkeypatch, installed, driver):
    """SQLAlchemy 2.1 turned postgresql:// from psycopg2 into psycopg 3."""
    import app.models as models

    urls = []
    monkeypatch.setattr(models, "find_spec", lambda name: name == installed or None)
    monkeypatch.setattr(models, "create_engine", lambda url, **_: urls.append(url))
    for scheme in ("postgresql", "postgres", "postgresql+asyncpg"):
        make_engine(f"{scheme}://u:p@host/db")
    assert [u.drivername for u in urls] == [f"postgresql+{driver}"] * 2 + ["postgresql+asyncpg"]
    assert urls[0].password == "p"
