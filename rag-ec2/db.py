"""Database connectivity shared by the EC2 importer and retriever."""

import os

import psycopg

from bundle_format import json_bytes

DATABASE = "rag_postgres_vec"


def connect(role):
    if not os.environ.get("PGHOST") or not os.environ.get("PGSSLROOTCERT"):
        raise ValueError("set PGHOST and PGSSLROOTCERT in the EC2 environment")
    return psycopg.connect(
        dbname=DATABASE,
        user=role,
        sslmode="verify-full",
        gssencmode="disable",
        client_encoding="UTF8",
        connect_timeout=3,
    )


def vector_literal(vector):
    # pgvector's text input is a bracketed list of numeric components.
    return json_bytes(vector).decode("ascii")
