RAG chatbot | EC2 package

Use the Word tutorial in order. It covers the AWS console, database roles and
passwords, TLS trust, importing a bundle, and running the private retriever.

sql/00_create_database.sql     Run as aipostgres in aiengiragpostgresdb.
sql/01_bootstrap.sql          Run as aipostgres in rag_postgres_vec.
sql/02_verify.sql             Run as aipostgres in rag_postgres_vec.
import_bundle.py              Validate or install a complete corpus snapshot.
write_pgpass.py               Create a 0600 role-specific password file.
install_retriever.sh          Install Gunicorn service files on Amazon Linux 2023.
make_retriever_certificate.sh Create the HTTPS certificate for the EC2 private IP.

For an existing imports directory, substitute its actual bundle path:

  python3.11 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python import_bundle.py /path/songkran.rag.zip --verify-only

The importer and retrieval service use libpq environmental settings and
require TLS verification. The importer uses rag_ingest. The service uses
rag_reader and listens privately on TCP 8443. Ollama stays on 127.0.0.1:11434.
