# EC2 BGE-M3 query-embedding service

The EC2 instance is the always-on query-embedding endpoint used by chat Lambda. The customer Mac performs document extraction, chunking and initial embeddings locally; it uploads vectors through API Gateway. The Mac does not need to remain online for chatbot queries.

PoC baseline:
- AMI: Amazon Linux 2023 x86_64.
- Instance: t3.large for a low-cost CPU PoC; increase size or use GPU if measured latency requires it.
- Disk: 30 GB gp3.
- Placement: public subnet for outbound model downloads, but no inbound public SSH rule.
- Access: attach AmazonSSMManagedInstanceCore and connect using Systems Manager Session Manager.
- Security group: inbound TCP 11434 from rag-lambda-sg only. Never allow 0.0.0.0/0.
- Ollama listens on 0.0.0.0:11434; the security group restricts access to the Lambda security group.

Install:
1. Connect using EC2 > Instances > select instance > Connect > Session Manager.
2. Upload this folder or paste/run setup_ollama.sh.
3. Run `chmod +x setup_ollama.sh && ./setup_ollama.sh`.
4. Run `./healthcheck.sh`.
5. Copy the EC2 private IPv4 address into Lambda OLLAMA_URL as `http://PRIVATE_IP:11434`.

Important:
- Use the same bge-m3 Ollama model release/digest on Mac and EC2.
- Keep port 11434 private. Ollama's local API is not an internet-facing authenticated API.
- For production, add an authenticated HTTPS reverse proxy/private load-balanced service, monitoring and capacity management.
- `verify_rds.sh` is an optional PostgreSQL connectivity check when EC2 is allowed to connect to RDS on TCP 5432.
