-- Run as the RDS master/admin user. Replace the role password placeholder first.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS public.rag_chunks (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    app_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    source_file_name TEXT NOT NULL,
    source_language TEXT NOT NULL DEFAULT 'unknown',
    chunk_text TEXT NOT NULL,
    embedding VECTOR(1024) NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_rag_chunk_scope UNIQUE (tenant_id, app_id, document_id, chunk_id)
);

CREATE INDEX IF NOT EXISTS ix_rag_chunks_scope_language
    ON public.rag_chunks (tenant_id, app_id, source_language);

CREATE INDEX IF NOT EXISTS ix_rag_chunks_embedding_hnsw
    ON public.rag_chunks USING hnsw (embedding vector_cosine_ops);

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_app_user') THEN
        CREATE ROLE rag_app_user LOGIN PASSWORD 'REPLACE_WITH_A_LONG_RANDOM_PASSWORD';
    END IF;
END
$$;

GRANT CONNECT ON DATABASE ragdb TO rag_app_user;
GRANT USAGE ON SCHEMA public TO rag_app_user;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.rag_chunks TO rag_app_user;
GRANT USAGE, SELECT ON SEQUENCE public.rag_chunks_id_seq TO rag_app_user;

ALTER TABLE public.rag_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.rag_chunks FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS rag_chunks_tenant_app_isolation ON public.rag_chunks;
CREATE POLICY rag_chunks_tenant_app_isolation
ON public.rag_chunks
USING (
    tenant_id = current_setting('app.tenant_id', true)
    AND app_id = current_setting('app.app_id', true)
)
WITH CHECK (
    tenant_id = current_setting('app.tenant_id', true)
    AND app_id = current_setting('app.app_id', true)
);

SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';
