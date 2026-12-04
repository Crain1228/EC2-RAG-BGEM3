"""BGE-M3 over Ollama's local HTTP interface."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from bundle_format import CONTEXT, MODEL, embedding_profile, json_bytes, validate_vector

BASE_URL = "http://127.0.0.1:11434"


class OllamaError(RuntimeError):
    pass


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# A proxy or redirect must never forward the customer's source text.
OPENER = build_opener(ProxyHandler({}), NoRedirects())


def call(path, payload=None, timeout=10):
    data = None if payload is None else json_bytes(payload)
    request = Request(BASE_URL + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with OPENER.open(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        raise OllamaError(f"Ollama {path} returned HTTP {error.code}") from None
    except (URLError, OSError, ValueError):
        raise OllamaError(f"local Ollama {path} failed at {BASE_URL}") from None


def local_profile():
    for item in call("/api/tags").get("models", []):
        if item.get("name") == MODEL or item.get("model") == MODEL:
            digest = item.get("digest", "")
            if isinstance(digest, str):
                try:
                    return embedding_profile(digest.removeprefix("sha256:").lower())
                except ValueError:
                    break
            break
    raise OllamaError(f"run ollama pull {MODEL} on this machine")


def local_version():
    version = call("/api/version").get("version")
    if not isinstance(version, str) or not version:
        raise OllamaError("could not read the local Ollama version")
    return version


def embed(texts, *, timeout=120, keep_alive="5m"):
    payload = {
        "model": MODEL,
        "input": texts,
        "truncate": False,
        "keep_alive": keep_alive,
        "options": {"num_ctx": CONTEXT},
    }
    response = call("/api/embed", payload, timeout)
    vectors = response.get("embeddings")
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise OllamaError("Ollama did not return one embedding per input")
    for vector in vectors:
        try:
            validate_vector(vector)
        except ValueError as error:
            raise OllamaError(str(error)) from None
    return vectors
