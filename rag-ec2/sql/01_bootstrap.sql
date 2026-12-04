\set ON_ERROR_STOP on
BEGIN;

DO $$
BEGIN
    IF current_user <> 'aipostgres' OR current_database() <> 'rag_postgres_vec' THEN
        RAISE EXCEPTION 'Connect as aipostgres to rag_postgres_vec';
    END IF;
    IF current_setting('server_encoding') <> 'UTF8' THEN
        RAISE EXCEPTION 'rag_postgres_vec must use UTF8 encoding';
    END IF;
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'rag_owner') THEN
        CREATE ROLE rag_owner NOLOGIN;
    END IF;
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'rag_ingest') THEN
        CREATE ROLE rag_ingest LOGIN;
    END IF;
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'rag_reader') THEN
        CREATE ROLE rag_reader LOGIN;
    END IF;
END
$$;

SELECT current_setting('server_version_num')::int >= 160000 AS pg16_or_later
\gset
\if :pg16_or_later
    GRANT rag_owner TO aipostgres WITH INHERIT TRUE, SET TRUE;
\else
    GRANT rag_owner TO aipostgres;
\endif
REVOKE ALL ON DATABASE rag_postgres_vec FROM PUBLIC;
REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT CONNECT ON DATABASE rag_postgres_vec TO rag_ingest, rag_reader;

CREATE SCHEMA IF NOT EXISTS rag_ext AUTHORIZATION aipostgres;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA rag_ext;
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT
        FROM pg_extension AS e
        JOIN pg_namespace AS n ON e.extnamespace = n.oid
        WHERE e.extname = 'vector' AND n.nspname = 'rag_ext'
    ) THEN
        RAISE EXCEPTION 'vector must be installed in schema rag_ext in this database';
    END IF;
END
$$;
REVOKE ALL ON SCHEMA rag_ext FROM PUBLIC;
GRANT USAGE ON SCHEMA rag_ext TO rag_owner, rag_ingest, rag_reader;

CREATE SCHEMA IF NOT EXISTS rag AUTHORIZATION rag_owner;
SET LOCAL ROLE rag_owner;
REVOKE ALL ON SCHEMA rag FROM PUBLIC;
GRANT USAGE ON SCHEMA rag TO rag_ingest, rag_reader;

CREATE TABLE IF NOT EXISTS rag.corpus (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    model_digest text NOT NULL CHECK (model_digest ~ '^[0-9a-f]{64}$'),
    chunks_sha256 text NOT NULL CHECK (chunks_sha256 ~ '^[0-9a-f]{64}$'),
    ollama_version text NOT NULL,
    chunk_count integer NOT NULL CHECK (chunk_count BETWEEN 1 AND 100000),
    language_counts jsonb NOT NULL CHECK (jsonb_typeof(language_counts) = 'object'),
    imported_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS rag.chunks (
    chunk_id text PRIMARY KEY CHECK (chunk_id ~ '^[0-9a-f]{64}$'),
    source text NOT NULL CHECK (char_length(source) BETWEEN 1 AND 300),
    lang text NOT NULL CHECK (lang IN ('zh-Hans', 'zh-Hant', 'th', 'en', 'vi')),
    chunk_index integer NOT NULL CHECK (chunk_index BETWEEN 1 AND 100000),
    content text NOT NULL CHECK (char_length(content) BETWEEN 1 AND 800),
    embedding rag_ext.vector(1024) NOT NULL,
    UNIQUE (source, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_lang_idx ON rag.chunks (lang);
GRANT SELECT, INSERT, DELETE ON rag.chunks TO rag_ingest;
GRANT SELECT, INSERT, UPDATE ON rag.corpus TO rag_ingest;
GRANT SELECT ON rag.chunks, rag.corpus TO rag_reader;
RESET ROLE;

ALTER ROLE rag_ingest IN DATABASE rag_postgres_vec SET search_path TO pg_catalog;
ALTER ROLE rag_reader IN DATABASE rag_postgres_vec SET search_path TO pg_catalog;
ALTER ROLE rag_reader IN DATABASE rag_postgres_vec SET default_transaction_read_only TO on;
ALTER ROLE rag_reader IN DATABASE rag_postgres_vec SET statement_timeout TO '3500ms';
COMMIT;
