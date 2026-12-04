#!/usr/bin/env bash
set -euo pipefail

if [[ $EUID -ne 0 || $# -ne 1 ]]; then
    echo "Usage: sudo bash make_retriever_certificate.sh EC2_PRIVATE_IPV4" >&2
    exit 1
fi
# Verify the address syntax before passing it into the OpenSSL option.
ip="$(python3.11 -c 'from ipaddress import IPv4Address; import sys; print(IPv4Address(sys.argv[1]))' "$1")"
cd /etc/rag-chatbot
if [[ -e retriever.key || -e retriever.crt ]]; then
    echo "Certificate files already exist. Keep or archive them before rotating." >&2
    exit 1
fi
umask 077
openssl req -config /dev/null -x509 -newkey rsa:2048 -sha256 -nodes -days 365 \
    -subj "/CN=rag-retriever" -addext "subjectAltName=IP:$ip" \
    -addext "basicConstraints=critical,CA:FALSE" \
    -addext "keyUsage=critical,digitalSignature,keyEncipherment" \
    -addext "extendedKeyUsage=serverAuth" \
    -keyout retriever.key -out retriever.crt
chown root:rag-svc retriever.key retriever.crt
chmod 0640 retriever.key
chmod 0644 retriever.crt
openssl x509 -in retriever.crt -noout -fingerprint -sha256 -enddate
