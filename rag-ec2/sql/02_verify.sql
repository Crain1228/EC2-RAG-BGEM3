\set ON_ERROR_STOP on
SELECT current_database(), current_user, current_setting('server_encoding') AS encoding;
SELECT ssl, version AS tls_version FROM pg_stat_ssl WHERE pid = pg_backend_pid();

SELECT extname, extversion, extnamespace::regnamespace AS extension_schema
FROM pg_extension WHERE extname = 'vector';

SELECT rolname, rolcanlogin, rolcreatedb, rolcreaterole
FROM pg_roles
WHERE rolname IN ('rag_owner', 'rag_ingest', 'rag_reader')
ORDER BY rolname;

SELECT
    has_table_privilege('rag_ingest', 'rag.chunks', 'INSERT') AS writer_can_insert,
    has_table_privilege('rag_reader', 'rag.chunks', 'SELECT') AS reader_can_select,
    has_table_privilege('rag_reader', 'rag.chunks', 'INSERT') AS reader_can_insert,
    has_schema_privilege('rag_reader', 'rag', 'CREATE') AS reader_can_create,
    has_database_privilege('rag_reader', 'rag_postgres_vec', 'TEMP') AS reader_can_create_temp;

SELECT lang, count(*) AS chunks,
       min(rag_ext.vector_dims(embedding)) AS min_dimensions,
       max(rag_ext.vector_dims(embedding)) AS max_dimensions
FROM rag.chunks GROUP BY lang ORDER BY lang;

SELECT chunk_count, language_counts, model_digest, imported_at FROM rag.corpus;
