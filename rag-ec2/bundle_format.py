"""Shared format for Mac exports and EC2 imports."""

from collections import Counter
import hashlib
import json
import math
from pathlib import PurePosixPath
import re
import unicodedata

from rag_contract import LANGUAGES

VERSION = 1
MODEL = "bge-m3:latest"
DIMENSIONS = 1024
CONTEXT = 8192
MAX_CHARS = 800
OVERLAP = 120
MAX_ROWS = 100_000
MAX_ROW_BYTES = 65_536
MAX_DATA_BYTES = 3 * 1024**3
MANIFEST_NAME = "manifest.json"
DATA_NAME = "chunks.jsonl"
SOURCE_SUFFIXES = (".txt", ".md", ".pdf", ".docx")
HEX = re.compile(r"[0-9a-f]{64}")


def json_bytes(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def valid_sha256(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def embedding_profile(digest):
    if not valid_sha256(digest):
        raise ValueError("model digest must be a lowercase SHA-256 hex string")
    return {
        "model": MODEL,
        "digest": digest,
        "dimensions": DIMENSIONS,
        "method": "ollama-dense-embed-v1",
        "num_ctx": CONTEXT,
    }


def normalize_text(value):
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", value)


def canonical_source(value):
    if not isinstance(value, str):
        raise ValueError("source path must be a string")
    value = unicodedata.normalize("NFC", value)
    parts = value.split("/")
    if (
        not 1 <= len(value) <= 300
        or any(part in {"", ".", ".."} for part in parts)
        or any(ord(ch) < 32 or ch in "\\:" for ch in value)
        or PurePosixPath(value).suffix.lower() not in SOURCE_SUFFIXES
    ):
        raise ValueError("source must be a relative POSIX path to a supported file")
    return value


def make_id(language, source, index, content):
    return hashlib.sha256(json_bytes([language, source, index, content])).hexdigest()


def validate_vector(vector):
    if not isinstance(vector, list) or len(vector) != DIMENSIONS:
        raise ValueError(f"expected {DIMENSIONS} embedding components")
    if any(type(item) not in (float, int) or not abs(item) <= 1.01 for item in vector):
        raise ValueError("embedding components must be finite normalized numbers")
    norm_squared = math.fsum(item * item for item in vector)
    if not 0.98 <= norm_squared <= 1.02:
        raise ValueError("embedding must have unit length within float tolerance")


def validate_manifest(manifest):
    if not isinstance(manifest, dict):
        raise ValueError("manifest is not a JSON object")
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != VERSION:
        raise ValueError("unsupported bundle schema_version")
    profile = manifest.get("embedding")
    if not isinstance(profile, dict) or profile != embedding_profile(profile.get("digest")):
        raise ValueError("unsupported embedding profile")
    if manifest.get("chunking") != {"max_chars": MAX_CHARS, "overlap_chars": OVERLAP}:
        raise ValueError("unsupported chunking configuration")
    count = manifest.get("chunk_count")
    counts = manifest.get("language_counts")
    if type(count) is not int or not 1 <= count <= MAX_ROWS:
        raise ValueError(f"chunk_count must be between 1 and {MAX_ROWS}")
    if (
        not isinstance(counts, dict)
        or any(lang not in LANGUAGES or type(n) is not int or n < 1 for lang, n in counts.items())
        or sum(counts.values()) != count
    ):
        raise ValueError("language_counts do not add up to chunk_count")
    if not valid_sha256(manifest.get("chunks_sha256")):
        raise ValueError("missing or invalid chunks_sha256")
    if not isinstance(manifest.get("ollama_version"), str) or not manifest["ollama_version"]:
        raise ValueError("missing Ollama version")


def validate_row(row):
    if not isinstance(row, dict):
        raise ValueError("record is not a JSON object")
    language, source = row.get("language"), row.get("source")
    index, text = row.get("chunk_index"), row.get("text")
    if language not in LANGUAGES or canonical_source(source) != source:
        raise ValueError("invalid language or noncanonical source")
    if type(index) is not int or not 1 <= index <= MAX_ROWS:
        raise ValueError("invalid chunk_index")
    if (
        not isinstance(text, str)
        or not 1 <= len(text) <= MAX_CHARS
        or text != text.strip()
        or text != normalize_text(text)
        or "\x00" in text
    ):
        raise ValueError("invalid chunk text")
    if row.get("id") != make_id(language, source, index, text):
        raise ValueError("invalid chunk ID")
    validate_vector(row.get("embedding"))


class Bundle:
    """Read the ZIP in place and validate every decoded UTF-8 row."""

    def __init__(self, archive):
        self.archive = archive
        if sorted(archive.namelist()) != sorted([MANIFEST_NAME, DATA_NAME]):
            raise ValueError("expected exactly manifest.json and chunks.jsonl at ZIP root")
        if not 0 < archive.getinfo(MANIFEST_NAME).file_size <= MAX_ROW_BYTES:
            raise ValueError("invalid manifest file size")
        if not 0 < archive.getinfo(DATA_NAME).file_size <= MAX_DATA_BYTES:
            raise ValueError("invalid chunks.jsonl file size")
        self.manifest = json.loads(archive.read(MANIFEST_NAME).decode("utf-8"))
        validate_manifest(self.manifest)

    def rows(self):
        digest = hashlib.sha256()
        counts = Counter()
        next_index = {}
        source_language = {}
        with self.archive.open(DATA_NAME) as data:
            for line_no in range(1, self.manifest["chunk_count"] + 2):
                raw = data.readline(MAX_ROW_BYTES + 1)
                if not raw:
                    break
                if len(raw) > MAX_ROW_BYTES or not raw.endswith(b"\n"):
                    raise ValueError(f"invalid line length or delimiter at record {line_no}")
                if line_no > self.manifest["chunk_count"]:
                    raise ValueError("chunk file contains more rows than the manifest")
                digest.update(raw)
                try:
                    row = json.loads(raw.decode("utf-8"))
                    validate_row(row)
                except (ValueError, RecursionError) as error:
                    raise ValueError(f"invalid record {line_no}") from error
                source, language = row["source"], row["language"]
                if source_language.setdefault(source, language) != language:
                    raise ValueError(f"source has multiple languages at record {line_no}")
                if row["chunk_index"] != next_index.get(source, 1):
                    raise ValueError(f"chunk indices are not consecutive at record {line_no}")
                next_index[source] = row["chunk_index"] + 1
                counts[language] += 1
                yield row
        if dict(counts) != self.manifest["language_counts"]:
            raise ValueError("record counts do not match the manifest")
        if digest.hexdigest() != self.manifest["chunks_sha256"]:
            raise ValueError("chunks.jsonl SHA-256 does not match the manifest")
