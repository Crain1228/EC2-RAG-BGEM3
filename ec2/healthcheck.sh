#!/usr/bin/env bash
set -euo pipefail
curl -fsS http://127.0.0.1:11434/api/embed \
  -H "Content-Type: application/json" \
  -d '{"model":"bge-m3","input":"multilingual retrieval health check"}' \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print("OK - BGE-M3 dimensions:", len(d["embeddings"][0]))'
