"""Initial schema

Before migrations existed the app created its tables with ``create_all``, which
never touches a table that is already there.  Databases in the field therefore
have no alembic_version table and may lack ``bib_feedback`` or
``arrivals.gallery_confidence``.  This revision creates only what is missing, so
the same upgrade path serves new and existing databases.

Revision ID: 0001
Revises:
Create Date: 2026-12-23

"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import context, op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # With --sql there is no database to look at: write the full schema
    inspector = None if context.is_offline_mode() else sa.inspect(op.get_bind())
    existing = set(inspector.get_table_names()) if inspector else set()

    if "races" not in existing:
        op.create_table(
            "races",
            sa.Column("id", sa.String(12), primary_key=True),
            sa.Column("name", sa.String(256), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=True),
            sa.Column("roi_polygon", sa.JSON(), nullable=True),
            sa.Column("finish_line", sa.JSON(), nullable=True),
            sa.Column("reading_zone", sa.JSON(), nullable=True),
        )

    if "arrivals" not in existing:
        op.create_table(
            "arrivals",
            sa.Column("id", sa.String(12), primary_key=True),
            sa.Column("race_id", sa.String(12), sa.ForeignKey("races.id"), nullable=False),
            sa.Column("track_id", sa.Integer(), nullable=True),
            sa.Column("timestamp_ms", sa.Float(), nullable=False),
            sa.Column("bib", sa.String(8), nullable=True),
            sa.Column("confidence", sa.Float(), nullable=True),
            sa.Column("candidates", sa.JSON(), nullable=True),
            sa.Column("status", sa.String(20), nullable=True),
            sa.Column("auto_position", sa.Integer(), nullable=True),
            sa.Column("manual_position", sa.Integer(), nullable=True),
            sa.Column("crossing_frame_path", sa.Text(), nullable=True),
            sa.Column("burst_dir", sa.Text(), nullable=True),
            sa.Column("merged_into", sa.String(12), nullable=True),
            sa.Column("gallery_confidence", sa.Float(), nullable=True),
        )
    elif "gallery_confidence" not in {c["name"] for c in inspector.get_columns("arrivals")}:
        op.add_column("arrivals", sa.Column("gallery_confidence", sa.Float(), nullable=True))

    if "bib_feedback" not in existing:
        op.create_table(
            "bib_feedback",
            sa.Column("id", sa.String(12), primary_key=True),
            sa.Column("race_id", sa.String(12), sa.ForeignKey("races.id"), nullable=False),
            sa.Column("arrival_id", sa.String(12), nullable=True),
            sa.Column("bib", sa.String(8), nullable=False),
            sa.Column("crop_path", sa.Text(), nullable=True),
            sa.Column("feature_vector", sa.JSON(), nullable=True),
            sa.Column("confirmed_at", sa.DateTime(), nullable=True),
        )
        op.create_index("ix_bib_feedback_bib", "bib_feedback", ["bib"])

    if "audit_logs" not in existing:
        op.create_table(
            "audit_logs",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("race_id", sa.String(12), sa.ForeignKey("races.id"), nullable=False),
            sa.Column("arrival_id", sa.String(12), nullable=True),
            sa.Column("action", sa.String(64), nullable=False),
            sa.Column("detail", sa.JSON(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=True),
        )


def downgrade() -> None:
    op.drop_table("audit_logs")
    op.drop_index("ix_bib_feedback_bib", table_name="bib_feedback")
    op.drop_table("bib_feedback")
    op.drop_table("arrivals")
    op.drop_table("races")
