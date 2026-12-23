"""races.video_path, arrivals.bib_crop_path and arrivals.bbox

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-23

"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import context, op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _add_missing(table: str, columns: list[sa.Column]) -> None:
    """SQLite commits DDL as it goes, so an interrupted run must be repeatable."""
    present: set[str] = set()
    if not context.is_offline_mode():
        present = {c["name"] for c in sa.inspect(op.get_bind()).get_columns(table)}
    for column in columns:
        if column.name not in present:
            op.add_column(table, column)


def upgrade() -> None:
    _add_missing("races", [sa.Column("video_path", sa.Text(), nullable=True)])
    _add_missing("arrivals", [
        sa.Column("bib_crop_path", sa.Text(), nullable=True),
        sa.Column("bbox", sa.JSON(), nullable=True),
    ])


def downgrade() -> None:
    with op.batch_alter_table("arrivals") as batch:
        batch.drop_column("bbox")
        batch.drop_column("bib_crop_path")
    with op.batch_alter_table("races") as batch:
        batch.drop_column("video_path")
