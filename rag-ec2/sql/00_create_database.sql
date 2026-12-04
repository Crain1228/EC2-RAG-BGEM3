\set ON_ERROR_STOP on

DO $$
BEGIN
    IF current_user <> 'aipostgres' OR current_database() = 'rag_postgres_vec' THEN
        RAISE EXCEPTION 'Connect as aipostgres to a maintenance database such as aiengiragpostgresdb';
    END IF;
END
$$;

-- CREATE DATABASE must run outside a transaction. Run with psql -f.
SELECT 'CREATE DATABASE rag_postgres_vec WITH OWNER aipostgres TEMPLATE template0 ENCODING ''UTF8'''
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'rag_postgres_vec')
\gexec
