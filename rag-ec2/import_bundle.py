#!/usr/bin/env python3
"""Validate a Mac bundle or install its complete snapshot on RDS PostgreSQL."""

import argparse
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zlib import error as CompressionError

import psycopg
from psycopg.types.json import Jsonb

from bundle_format import Bundle
from db import connect, vector_literal
from ollama_embed import OllamaError, local_profile, local_version

IMPORT_LOCK = 1024202601


def verify(bundle):
    for _ in bundle.rows():
        pass


def install(bundle, replace_existing):
    manifest = bundle.manifest
    if local_profile() != manifest["embedding"]:
        raise ValueError("EC2 Ollama model digest differs from the Mac bundle")
    if local_version() != manifest["ollama_version"]:
        print("Ollama versions differ. Verify the multilingual sample and use matching versions where possible.")
    signature = (manifest["chunks_sha256"], manifest["embedding"]["digest"])
    with connect("rag_ingest") as db:
        db.execute("SET LOCAL lock_timeout TO '5s'")
        if not db.execute("SELECT pg_try_advisory_xact_lock(%s::bigint)", (IMPORT_LOCK,)).fetchone()[0]:
            raise ValueError("another import is running. Retry after it finishes.")
        existing = db.execute(
            "SELECT chunks_sha256, model_digest FROM rag.corpus WHERE singleton"
        ).fetchone()
        if existing == signature:
            verify(bundle)
            return "Already installed and verified"
        has_rows = existing or db.execute("SELECT EXISTS (SELECT FROM rag.chunks)").fetchone()[0]
        if has_rows and not replace_existing:
            raise ValueError("a different snapshot is present. Use --replace-existing to replace the entire corpus.")
        db.execute("DELETE FROM rag.chunks")
        with db.cursor().copy(
            "COPY rag.chunks (chunk_id, source, lang, chunk_index, content, embedding) FROM STDIN"
        ) as copy:
            for row in bundle.rows():
                copy.write_row((
                    row["id"], row["source"], row["language"], row["chunk_index"],
                    row["text"], vector_literal(row["embedding"]),
                ))
        db.execute(
            """
            INSERT INTO rag.corpus
                (singleton, chunks_sha256, model_digest, ollama_version, chunk_count, language_counts)
            VALUES (true, %s, %s, %s, %s, %s)
            ON CONFLICT (singleton) DO UPDATE SET
                chunks_sha256 = EXCLUDED.chunks_sha256,
                model_digest = EXCLUDED.model_digest,
                ollama_version = EXCLUDED.ollama_version,
                chunk_count = EXCLUDED.chunk_count,
                language_counts = EXCLUDED.language_counts,
                imported_at = now()
            """,
            (*signature, manifest["ollama_version"], manifest["chunk_count"], Jsonb(manifest["language_counts"])),
        )
    return "Installed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--replace-existing", action="store_true")
    args = parser.parse_args()
    try:
        with ZipFile(args.bundle) as archive:
            bundle = Bundle(archive)
            if args.verify_only:
                verify(bundle)
                result = "Verified"
            else:
                result = install(bundle, args.replace_existing)
    except psycopg.Error as error:
        code = error.sqlstate or type(error).__name__
        detail = ""
        if error.sqlstate is None:
            detail = f" {str(error).splitlines()[0]}"
        parser.exit(1, f"Import failed with database error {code}.{detail}\n")
    except (ValueError, OSError, BadZipFile, CompressionError, RuntimeError) as error:
        parser.exit(1, f"Import failed: {error}\n")
    print(f"{result}: {bundle.manifest['chunk_count']} chunks")
    print(bundle.manifest["language_counts"])


if __name__ == "__main__":
    main()
