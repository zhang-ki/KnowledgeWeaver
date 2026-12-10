from __future__ import annotations

import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from knowledge_weaver.storage.schema import Base

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)
target_metadata = Base.metadata


_DEFAULT_DB_URL = "postgresql+psycopg://localhost/knowledge_weaver"


def run_migrations_offline() -> None:
    url = (
        os.environ.get("KW_DATABASE_URL")
        or config.get_main_option("sqlalchemy.url")
        or _DEFAULT_DB_URL
    )
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    url = (
        os.environ.get("KW_DATABASE_URL")
        or config.get_main_option("sqlalchemy.url")
        or _DEFAULT_DB_URL
    )
    configuration = config.get_section(config.config_ini_section) or {}
    configuration["sqlalchemy.url"] = url.replace("postgresql://", "postgresql+psycopg://", 1)
    connectable = engine_from_config(configuration, prefix="sqlalchemy.", poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
