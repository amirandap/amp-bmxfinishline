"""Video path, calibration size, bib crops and the edited flag

races: video_path, calibration_size
arrivals: bib_crop_path, bbox, edited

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
    _add_missing("races", [
        sa.Column("video_path", sa.Text(), nullable=True),
        sa.Column("calibration_size", sa.JSON(), nullable=True),
    ])
    _add_missing("arrivals", [
        sa.Column("bib_crop_path", sa.Text(), nullable=True),
        sa.Column("bbox", sa.JSON(), nullable=True),
        sa.Column("edited", sa.Boolean(), nullable=False, server_default=sa.false()),
    ])
    # Re-processing deletes rows nobody edited, so mark the work people already did
    op.execute(
        "UPDATE arrivals SET edited = true WHERE status = 'MANUAL_OK' OR id IN "
        "(SELECT arrival_id FROM audit_logs WHERE action IN ('patch_arrival', 'merge'))"
    )


def downgrade() -> None:
    # Not batch_alter_table: on SQLite that drops and recreates the table, which the
    # foreign keys forbid as soon as a race has arrivals.  DROP COLUMN needs SQLite 3.35.
    for table, columns in (
        ("arrivals", ("edited", "bbox", "bib_crop_path")),
        ("races", ("calibration_size", "video_path")),
    ):
        for column in columns:
            op.drop_column(table, column)
