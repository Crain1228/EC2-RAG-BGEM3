"""Private HTTPS retrieval service on EC2."""

import math
import os

from flask import Flask, jsonify, request
import psycopg
from psycopg.rows import dict_row

from db import connect, vector_literal
from ollama_embed import OllamaError, embed, local_profile, local_version
from rag_contract import LANGUAGES, require_question

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8192
app.json.ensure_ascii = False

MIN_SIMILARITY = float(os.environ.get("RAG_MIN_SIMILARITY", "0.42"))
if not math.isfinite(MIN_SIMILARITY) or not 0.0 <= MIN_SIMILARITY <= 1.0:
    raise ValueError("RAG_MIN_SIMILARITY must be between 0 and 1")

CORPUS = """
    SELECT model_digest, chunk_count, language_counts, ollama_version
    FROM rag.corpus WHERE singleton
"""
SEARCH = """
    WITH query AS (SELECT %s::rag_ext.vector(1024) AS embedding)
    SELECT hit.chunk_id, hit.source, hit.chunk_index, hit.lang AS language,
           hit.content AS excerpt, greatest(-1.0, least(1.0, 1.0 - hit.distance)) AS similarity
    FROM unnest(%s::text[]) AS requested(lang)
    CROSS JOIN query
    CROSS JOIN LATERAL (
        SELECT chunk_id, source, chunk_index, lang, content,
               embedding OPERATOR(rag_ext.<=>) query.embedding AS distance
        FROM rag.chunks
        WHERE lang = requested.lang
        ORDER BY distance, chunk_id
        LIMIT 1
    ) AS hit
    WHERE 1.0 - hit.distance >= %s
    ORDER BY hit.distance, hit.chunk_id
"""


class CorpusUnavailable(RuntimeError):
    pass


def check_corpus(cursor, digest):
    metadata = cursor.execute(CORPUS).fetchone()
    if metadata is None:
        raise CorpusUnavailable("corpus_not_imported")
    if metadata["model_digest"] != digest:
        raise CorpusUnavailable("model_digest_mismatch")
    return metadata


def sources_for(question):
    profile = local_profile()
    vector = embed([question], timeout=8, keep_alive="30m")[0]
    if local_profile() != profile:
        raise CorpusUnavailable("model_changed_during_retrieval")
    with connect("rag_reader") as conn:
        # Both reads must refer to the same snapshot during a concurrent re-import.
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        with conn.cursor(row_factory=dict_row) as cursor:
            check_corpus(cursor, profile["digest"])
            matches = cursor.execute(
                SEARCH, (vector_literal(vector), list(LANGUAGES), MIN_SIMILARITY)
            ).fetchall()
    return matches


@app.errorhandler(413)
def body_too_large(_error):
    return jsonify(error="body_too_large"), 413


@app.errorhandler(CorpusUnavailable)
def corpus_error(error):
    app.logger.warning("retriever unavailable: %s", error)
    return jsonify(error=str(error)), 503


@app.errorhandler(OllamaError)
@app.errorhandler(psycopg.Error)
def dependency_error(error):
    app.logger.warning("retriever dependency failed: %s", type(error).__name__)
    return jsonify(error="dependency_unavailable"), 503


@app.get("/health")
def health():
    profile = local_profile()
    with connect("rag_reader") as conn, conn.cursor(row_factory=dict_row) as cursor:
        metadata = check_corpus(cursor, profile["digest"])
    return jsonify(status="ready", local_ollama_version=local_version(), **metadata)


@app.post("/retrieve")
def retrieve():
    body = request.get_json(silent=True)
    try:
        if not isinstance(body, dict):
            raise ValueError("expected a JSON object")
        question = require_question(body.get("question"))
    except ValueError as error:
        return jsonify(error="invalid_question", message=str(error)), 400
    return jsonify(matches=sources_for(question))
