#!/usr/bin/env bash
set -euo pipefail
: "${PGHOST:?Set PGHOST to the private RDS endpoint}"
: "${PGDATABASE:=ragdb}"
: "${PGUSER:?Set PGUSER}"
: "${PGPASSWORD:?Set PGPASSWORD}"
: "${PGPORT:=5432}"
psql "host=$PGHOST port=$PGPORT dbname=$PGDATABASE user=$PGUSER sslmode=require" \
  -c "SELECT version();" \
  -c "SELECT extname, extversion FROM pg_extension WHERE extname='vector';" \
  -c "SELECT count(*) AS chunk_count FROM public.rag_chunks;"
