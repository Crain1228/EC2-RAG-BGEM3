#!/usr/bin/env bash
set -euo pipefail

if ! command -v ollama >/dev/null 2>&1; then
  curl -fsSL https://ollama.com/install.sh | sh
fi

sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/override.conf >/dev/null <<'EOF'
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
Environment="OLLAMA_KEEP_ALIVE=10m"
EOF

sudo systemctl daemon-reload
sudo systemctl enable ollama
sudo systemctl restart ollama || sudo systemctl start ollama
ollama pull bge-m3

echo "Ollama version:"
ollama --version
echo "BGE-M3 model information:"
ollama show bge-m3

echo "Testing local embedding endpoint..."
curl -fsS http://127.0.0.1:11434/api/embed \
  -H "Content-Type: application/json" \
  -d '{"model":"bge-m3","input":"Thailand Songkran festival"}' \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print("Embedding dimensions:", len(d["embeddings"][0]))'

echo "Setup completed. Allow TCP/11434 only from rag-lambda-sg."
