"""Alembic environment – wires up the app's SQLAlchemy metadata and DB URL."""

from __future__ import annotations

import os
import sys
from logging.config import fileConfig

from alembic import context

# Make sure the project root is on sys.path so we can import app.*
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Import models so their metadata is populated
from app.models import Base, make_engine  # noqa: E402
from app.models import tables  # noqa: E402, F401 – registers ORM classes

# this is the Alembic Config object
config = context.config

# Only the command line has a config file; init_db() builds its Config in code
# and keeps the logging setup of the app.
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _get_url() -> str:
    """sqlalchemy.url when somebody set it, else the URL the app itself uses."""
    from app.config import get_config

    return config.get_main_option("sqlalchemy.url") or get_config().database.url


def run_migrations_offline() -> None:
    """Emit SQL instead of running it (no DBAPI connection required)."""
    context.configure(
        url=_get_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def _run_with(connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        # SQLite can't ALTER most things in place
        render_as_batch=connection.dialect.name == "sqlite",
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations on the caller's connection, or on our own from the CLI."""
    connection = config.attributes.get("connection")
    if connection is not None:
        _run_with(connection)
        return

    engine = make_engine(_get_url())
    try:
        with engine.begin() as own_connection:
            _run_with(own_connection)
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
