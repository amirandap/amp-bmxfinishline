"""SQLAlchemy database engine & session helpers."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import Session, sessionmaker, DeclarativeBase

from app.config import get_config

_MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"

# The pipeline thread and the API write to the same file; wait for the other
# writer this long instead of failing with "database is locked".
_SQLITE_BUSY_TIMEOUT_MS = 15_000


class Base(DeclarativeBase):
    pass


_engine = None
_SessionLocal = None


def _set_sqlite_pragmas(dbapi_connection, _record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
    cursor.execute("PRAGMA foreign_keys=ON")
    # Readers don't block the writer and vice versa
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.close()


def make_engine(url: str) -> Engine:
    parsed = make_url(url)
    if parsed.get_backend_name() != "sqlite":
        if parsed.drivername in ("postgresql", "postgres"):
            # Which driver a plain postgresql:// means depends on the SQLAlchemy
            # version (2.1 changed it), so pick the one that is installed
            driver = "psycopg2" if find_spec("psycopg2") else "psycopg"
            parsed = parsed.set(drivername=f"postgresql+{driver}")
        # A laptop or a small server can sit idle for hours between races
        return create_engine(parsed, pool_pre_ping=True)

    if parsed.database and parsed.database != ":memory:" and not parsed.database.startswith("file:"):
        Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, connect_args={"check_same_thread": False})
    event.listen(engine, "connect", _set_sqlite_pragmas)
    return engine


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = make_engine(get_config().database.url)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine(), autoflush=False, expire_on_commit=False)
    return _SessionLocal


def reset_engine() -> None:
    """Drop the cached engine so the next use reads the configured URL again."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None


def init_db(engine: Engine | None = None) -> None:
    """Bring the database to the newest schema.

    Works for a new database, one already at head, and one made by the
    ``create_all`` of earlier versions (0001 fills in what those are missing).
    """
    from alembic import command
    from alembic.config import Config

    # Built in code, not from alembic.ini: that file's paths are relative to the
    # cwd, and its [logging] sections would replace the app's logging setup.
    cfg = Config()
    cfg.set_main_option("script_location", str(_MIGRATIONS_DIR).replace("%", "%%"))
    with (engine or get_engine()).begin() as connection:
        cfg.attributes["connection"] = connection
        command.upgrade(cfg, "head")


def get_db():
    """FastAPI dependency yielding a DB session."""
    factory = get_session_factory()
    db = factory()
    try:
        yield db
    finally:
        db.close()
