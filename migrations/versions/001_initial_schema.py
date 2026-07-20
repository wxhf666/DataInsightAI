"""初始 schema：conversations + analysis_reports

Revision ID: 001
Revises: None
Create Date: 2026-07-20
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = "001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("session_id", sa.String(64), index=True, nullable=False),
        sa.Column("user_query", sa.Text, nullable=False),
        sa.Column("intent", sa.String(64)),
        sa.Column("response", sa.Text),
        sa.Column("metadata", sa.JSON),
        sa.Column("created_at", sa.DateTime),
    )
    op.create_table(
        "analysis_reports",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("session_id", sa.String(64), index=True, nullable=False),
        sa.Column("filename", sa.String(256)),
        sa.Column("report_markdown", sa.Text),
        sa.Column("charts_json", sa.Text),
        sa.Column("created_at", sa.DateTime),
    )


def downgrade() -> None:
    op.drop_table("analysis_reports")
    op.drop_table("conversations")
