"""Create B03 fact tables and generation membership constraints."""

import sqlalchemy as sa
from alembic import op

from knowledge_weaver.storage.schema import Base

revision = "0001_b03_fact_store"
down_revision = None
branch_labels = None
depends_on = None


# Keep later revisions' tables out of the original B03 migration.
_TABLE_NAMES = (
    "corpora",
    "sources",
    "source_versions",
    "documents",
    "source_version_documents",
    "blocks",
    "chunks",
    "provenance",
    "evidence",
    "entities",
    "mentions",
    "relations",
    "relation_evidence",
    "generations",
    "generation_source_versions",
    "generation_documents",
    "generation_chunks",
    "generation_evidence",
    "generation_provenance",
    "generation_entities",
    "generation_mentions",
    "generation_relations",
    "query_leases",
    "jobs",
    "queries",
    "investigations",
    "retrieval_records",
    "answers",
)


def upgrade() -> None:
    Base.metadata.create_all(
        bind=op.get_bind(),
        tables=[Base.metadata.tables[name] for name in _TABLE_NAMES],
        checkfirst=True,
    )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())
    if "corpora" in existing_tables:
        existing_fks = {item["name"] for item in inspector.get_foreign_keys("corpora")}
        if "fk_corpora_active_generation_same_corpus" in existing_fks:
            op.drop_constraint(
                "fk_corpora_active_generation_same_corpus",
                "corpora",
                type_="foreignkey",
            )
    target_names = set(_TABLE_NAMES)
    for table in reversed(Base.metadata.sorted_tables):
        if table.name in target_names and table.name in existing_tables:
            op.drop_table(table.name)
