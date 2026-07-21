"""Add analysis_tasks table for task tracking.

Revision ID: 003
Revises: 002
Create Date: 2026-07-21
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "003"
down_revision: Union[str, None] = "002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "analysis_tasks",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("task_id", sa.String(32), nullable=False),
        sa.Column("session_id", sa.String(64), nullable=False, index=True),
        sa.Column("status", sa.String(16), server_default="queued"),
        sa.Column("user_query", sa.Text(), nullable=False),
        sa.Column("intent", sa.String(64)),
        sa.Column("response", sa.Text()),
        sa.Column("error_message", sa.Text()),
        sa.Column("elapsed_seconds", sa.Integer()),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("task_id"),
    )
    op.create_index("ix_analysis_tasks_task_id", "analysis_tasks", ["task_id"])


def downgrade() -> None:
    op.drop_index("ix_analysis_tasks_task_id")
    op.drop_table("analysis_tasks")
