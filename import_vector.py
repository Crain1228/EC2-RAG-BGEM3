#!/usr/bin/env python3
"""Import precomputed BGE-M3 JSONL vectors into the existing public.rag_chunks table."""
import argparse
import getpass
import json
import math
import os
import struct
from pathlib import Path

UPSERT = """
INSERT INTO public.rag_chunks
 (tenant_id, app_id, document_id, chunk_id, source_file_name,
  source_language, chunk_text, embedding, metadata)
VALUES (%s,%s,%s,%s,%s,%s,%s,%s::vector,%s::jsonb)
ON CONFLICT (tenant_id,app_id,document_id,chunk_id)
DO UPDATE SET source_file_name=EXCLUDED.source_file_name,
 source_language=EXCLUDED.source_language, chunk_text=EXCLUDED.chunk_text,
 embedding=EXCLUDED.embedding, metadata=EXCLUDED.metadata, updated_at=NOW()
"""


def field(obj, path):
    for part in path.split('.'):
        if not isinstance(obj, dict) or part not in obj:
            raise ValueError(f'missing field: {path}')
        obj = obj[part]
    return obj


def text_field(obj, path, allow_int=False):
    val = field(obj, path)
    if allow_int and type(val) is int:
        val = str(val)
    if not isinstance(val, str) or not val.strip() or '\x00' in val:
        raise ValueError(f'{path} must be a nonempty string without NUL')
    return val


def vector_literal(value):
    if not isinstance(value, list) or len(value) != 1024:
        raise ValueError('embedding must be an array of exactly 1024 numbers')
    numbers = []
    for item in value:
        if type(item) not in (int, float):
            raise ValueError('embedding elements must be JSON numbers')
        try:
            n = struct.unpack('f', struct.pack('f', float(item)))[0]
        except (OverflowError, struct.error) as exc:
            raise ValueError('embedding element is out of float32 range') from exc
        if not math.isfinite(n):
            raise ValueError('embedding contains nonfinite numbers')
        numbers.append(n)
    if not any(numbers):
        raise ValueError('zero vector is not valid for cosine retrieval')
    return '[' + ','.join(format(n, '.9g') for n in numbers) + ']'


def parse_rows(args):
    seen = set()
    with args.chunks.open(encoding='utf-8-sig') as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError('each line must be a JSON object')
                doc = text_field(obj, args.document_field, True)
                chunk = text_field(obj, args.chunk_field, True)
                key = (doc, chunk)
                if key in seen:
                    raise ValueError('duplicate document_id/chunk_id in input')
                seen.add(key)
                for k, expected in [('tenant_id', args.tenant), ('app_id', args.app)]:
                    if k in obj and obj[k] != expected:
                        raise ValueError(f'input {k} does not match selected scope')
                filename = text_field(obj, args.source_field)
                lang = text_field(obj, args.language_field)
                content = text_field(obj, args.text_field)
                vector = vector_literal(field(obj, args.vector_field))
                metadata = obj.get('metadata', {})
                if not isinstance(metadata, dict):
                    raise ValueError('metadata must be an object')
                metadata = dict(metadata)
                metadata.update({'import_manifest': args.manifest.name,
                                 'embedding_model': 'bge-m3',
                                 'embedding_dimensions': 1024})
                yield (args.tenant, args.app, doc, chunk, filename, lang,
                       content, vector, json.dumps(metadata, ensure_ascii=False, allow_nan=False))
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f'JSONL line {line_no}: {exc}') from exc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--chunks', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--tenant', required=True)
    p.add_argument('--app', required=True)
    p.add_argument('--document-field', default='document_id')
    p.add_argument('--chunk-field', default='chunk_id')
    p.add_argument('--source-field', default='source_file_name')
    p.add_argument('--language-field', default='source_language')
    p.add_argument('--text-field', default='text')
    p.add_argument('--vector-field', default='embedding')
    p.add_argument('--batch-size', type=int, default=100)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if not (1 <= args.batch_size <= 1000):
        p.error('--batch-size must be 1..1000')
    if not args.tenant.strip() or not args.app.strip():
        p.error('scope cannot be empty')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    if not isinstance(manifest, dict):
        p.error('manifest must be a JSON object')
    # The exporter manifest schema is unknown; do not guess or assert a checksum.
    print('Manifest parsed. Operator must verify model digest, counts and any checksum.')
    if args.dry_run:
        counts = {}
        for row in parse_rows(args):
            counts[row[5]] = counts.get(row[5], 0) + 1
        if not counts:
            raise ValueError('no records in JSONL')
        print(f'Dry run OK: {sum(counts.values())} chunks; languages: {counts}')
        return
    import psycopg
    password = None
    if not os.getenv('PGPASSWORD') and not os.getenv('PGPASSFILE') and not Path.home().joinpath('.pgpass').exists():
        password = getpass.getpass('PostgreSQL password: ')
    kwargs = {'connect_timeout': 10}
    if password is not None:
        kwargs['password'] = password
    total = 0
    counts = {}
    with psycopg.connect('', **kwargs) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT set_config('app.tenant_id', %s, true)", (args.tenant,))
            cur.execute("SELECT set_config('app.app_id', %s, true)", (args.app,))
            batch = []
            for row in parse_rows(args):
                batch.append(row)
                counts[row[5]] = counts.get(row[5], 0) + 1
                if len(batch) >= args.batch_size:
                    cur.executemany(UPSERT, batch)
                    total += len(batch)
                    print(f'Processed {total} rows (not yet committed)')
                    batch.clear()
            if batch:
                cur.executemany(UPSERT, batch)
                total += len(batch)
            if total == 0:
                raise ValueError('no records in JSONL')
    print(f'Committed {total} upserted chunks; languages: {counts}')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        raise SystemExit(f'Import failed: {exc}') from exc
