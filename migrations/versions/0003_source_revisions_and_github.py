"""Add GitHub repository sources, SourceRevision history, and Generation-Revision linkage."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003_source_revisions_and_github"
down_revision = "0002_corpus_active_generation_fk"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())
    json_type = (
        postgresql.JSONB(astext_type=sa.Text()) if bind.dialect.name == "postgresql" else sa.JSON()
    )

    if "github_sources" not in existing_tables:
        op.create_table(
            "github_sources",
            sa.Column(
                "source_id",
                sa.String(36),
                sa.ForeignKey("sources.id", ondelete="CASCADE"),
                primary_key=True,
            ),
            sa.Column("repo_url", sa.Text(), nullable=False),
            sa.Column("owner", sa.String(200), nullable=False),
            sa.Column("repo_name", sa.String(200), nullable=False),
            sa.Column("ref_kind", sa.String(16), nullable=False),
            sa.Column("ref_name", sa.Text(), nullable=True),
            sa.Column("default_branch", sa.Text(), nullable=True),
            sa.Column("is_private", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("local_checkout_path", sa.Text(), nullable=False),
            sa.Column("last_commit_sha", sa.String(64), nullable=True),
            sa.Column("last_synced_at", sa.DateTime(timezone=True), nullable=True),
        )

    if "source_revisions" not in existing_tables:
        op.create_table(
            "source_revisions",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column(
                "source_id",
                sa.String(36),
                sa.ForeignKey("sources.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column(
                "source_version_id",
                sa.String(36),
                sa.ForeignKey("source_versions.id", ondelete="SET NULL"),
                nullable=True,
            ),
            sa.Column("origin_type", sa.String(16), nullable=False),
            sa.Column("commit_sha", sa.String(64), nullable=True),
            sa.Column("tree_sha", sa.String(64), nullable=True),
            sa.Column("branch", sa.Text(), nullable=True),
            sa.Column("tag", sa.Text(), nullable=True),
            sa.Column("parent_commit", sa.String(64), nullable=True),
            sa.Column(
                "parent_revision_id",
                sa.String(36),
                sa.ForeignKey("source_revisions.id", ondelete="SET NULL"),
                nullable=True,
            ),
            sa.Column("manifest_hash", sa.String(64), nullable=False),
            sa.Column("imported_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("revision_status", sa.String(16), nullable=False),
            sa.Column("file_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("metadata_json", json_type, nullable=False),
            sa.UniqueConstraint("source_id", "manifest_hash", name="uq_source_revision_manifest"),
        )
        op.create_index("ix_source_revisions_source_id", "source_revisions", ["source_id"])
        op.create_index(
            "ix_source_revisions_source_version_id", "source_revisions", ["source_version_id"]
        )
        op.create_index("ix_source_revisions_commit_sha", "source_revisions", ["commit_sha"])

    if "generation_source_revisions" not in existing_tables:
        op.create_table(
            "generation_source_revisions",
            sa.Column(
                "generation_id",
                sa.String(36),
                sa.ForeignKey("generations.id", ondelete="CASCADE"),
                primary_key=True,
            ),
            sa.Column(
                "revision_id",
                sa.String(36),
                sa.ForeignKey("source_revisions.id", ondelete="CASCADE"),
                primary_key=True,
            ),
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    if "generation_source_revisions" in existing_tables:
        op.drop_table("generation_source_revisions")
    if "source_revisions" in existing_tables:
        op.drop_table("source_revisions")
    if "github_sources" in existing_tables:
        op.drop_table("github_sources")
