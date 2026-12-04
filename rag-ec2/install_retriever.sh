#!/usr/bin/env bash
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "Run this installer with sudo from the extracted EC2 package." >&2
    exit 1
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if ! id -u rag-svc >/dev/null 2>&1; then
    useradd --system --user-group --home-dir /opt/rag-chatbot --shell /sbin/nologin rag-svc
fi
install -d -m 0755 -o root -g root /opt/rag-chatbot
install -d -m 0750 -o root -g rag-svc /etc/rag-chatbot
install -m 0644 bundle_format.py rag_contract.py ollama_embed.py db.py \
    retriever.py write_pgpass.py requirements.txt /opt/rag-chatbot/
if [[ ! -x /opt/rag-chatbot/.venv/bin/python ]]; then
    python3.11 -m venv /opt/rag-chatbot/.venv
fi
/opt/rag-chatbot/.venv/bin/python -m pip install \
    --disable-pip-version-check -r /opt/rag-chatbot/requirements.txt
install -m 0644 service/rag-retriever.service /etc/systemd/system/
if [[ ! -e /etc/rag-chatbot/retriever.env ]]; then
    install -m 0640 -o root -g rag-svc service/retriever.env.example /etc/rag-chatbot/retriever.env
fi
systemctl daemon-reload
echo "Installed the retriever. Configure /etc/rag-chatbot/retriever.env before starting it."
