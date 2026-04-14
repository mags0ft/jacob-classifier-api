"""
Provides the API endpoints.
"""

import time
from re import split
from string import hexdigits

from flask import Blueprint, request

from .classifier_model import (
    tokenize_text,
    get_number_of_tokens,
    get_max_number_of_tokens,
    rate_sequence,
    rate_sequences_batch,
    MODEL,
)
from .config import MAX_PAYLOAD_TEXT_LENGTH, MAX_BATCH_SIZE
from .rate_limiting import limiter, db

api_v1_bp = Blueprint("api", __name__, url_prefix="/v1")

hpc_limit = limiter.shared_limit(
    "60/hour",
    scope="hpc",
    exempt_when=lambda: request.headers.get("Authentication", "").startswith("Bearer "),
)


def check_payload_constraints(payload: dict[str, str]) -> dict[str, str] | None:
    """
    Checks if all constraints by the payload are fulfilled.
    """

    if auth_header := request.headers.get("Authentication", ""):
        token = auth_header.strip().split()[-1]

        if len(token) != 24 or any([c not in hexdigits for c in token]):
            return {"status": "error", "details": "invalid key format"}, 403

        if db.get(f"api-key-{token}") != "ok":
            return {"status": "error", "details": "invalid API key"}, 403

    if not "text" in payload:
        return {
            "status": "error",
            "details": 'payload must include "text" field',
        }, 400

    if len(payload["text"]) > MAX_PAYLOAD_TEXT_LENGTH:
        return (
            {
                "status": "error",
                "details": f"payload exceeds limit of \
{MAX_PAYLOAD_TEXT_LENGTH} chars",
            },
            400,
        )

    if "accuracy" in payload:
        if not isinstance(payload["accuracy"], int):
            return {"status": "error", "details": f"accuracy parameter must be integer"}

        acc = payload["accuracy"]

        if acc < 1 or acc > 10:
            return {
                "status": "error",
                "details": "request must satisfy 0 < accuracy <= 10",
            }

    return None


@api_v1_bp.route("/rate", methods=["POST"])
@hpc_limit
def rate_sequence_endpoint():
    """
    API endpoint for rating a sequence.
    """

    start_time = time.time()

    payload = request.json

    if response := check_payload_constraints(payload):
        return response

    seq = tokenize_text(payload["text"])
    n_tokens = get_number_of_tokens(seq)
    max_tokens = get_max_number_of_tokens()

    if n_tokens > max_tokens:
        return (
            {
                "status": "error",
                "details": f"payload encodes as {n_tokens} tokens, which \
exceeds the limit of {max_tokens} tokens",
            },
            400,
        )

    score = rate_sequence(seq)

    return {
        "status": "success",
        "score": round(score * 100, 1),
        "elapsed": time.time() - start_time,
    }


def reconsolidate_splits(chunks: list[str]) -> list[str]:
    """
    Re-combines single-char splits like...

    ["Hello, World", "!", " I am a person", "."]

    back to ...

    ["Hello, World!", " I am a person."]
    """

    output = []

    cur = ""
    for chunk in chunks:
        if not cur:
            cur = chunk
            continue

        if cur and len(chunk) == 1:
            cur += chunk

        output.append(cur)
        cur = ""
        
    if cur:
        output.append(cur)

    return output


def chunk_text(text: str, max_chunk_len: int = 1) -> list[str]:
    """
    Chunks up the text into smaller pieces, so they can be computed with more
    respect to the locality of text passages by the model.
    """

    chunks = []
    split_text = split(r"(\n|\!|\?|\:|\.|\t)", text)
    split_text = reconsolidate_splits(split_text)
    cur_chunk = {"begin": 0, "end": 0, "text": ""}
    ptr = 0

    for part in split_text:
        part_len = len(part)
        ptr += part_len

        if ((len(cur_chunk["text"]) + part_len) / MODEL.chars_per_tok) < max_chunk_len:
            cur_chunk["text"] += part
            cur_chunk["end"] = ptr
            continue

        chunks.append(cur_chunk)
        cur_chunk = {"begin": ptr - part_len, "end": ptr, "text": part}

    if cur_chunk["text"]:
        chunks.append(cur_chunk)

    return chunks


@api_v1_bp.route("/annotate", methods=["POST"])
@hpc_limit
def annotate_endpoint():
    """
    API endpoint for annotating longer texts.
    """

    start_time = time.time()

    payload: dict[str, str | int] = request.json

    if response := check_payload_constraints(payload):
        return response

    # 0.7 to account for slight inaccuracy (because we're assuming that
    # 1 tok = 4 chars)
    max_len = round(0.7 * get_max_number_of_tokens() / (2 * payload.get("accuracy", 1)))

    chunks = chunk_text(payload["text"], max_len)
    n_chunks = len(chunks)
    batches = []

    ptr = 0
    while ptr < n_chunks:
        batches.append(chunks[ptr : min(ptr + MAX_BATCH_SIZE, n_chunks)])
        ptr += MAX_BATCH_SIZE

    annotations = []
    for batch in batches:
        tokens_batch = tokenize_text([chunk["text"] for chunk in batch], True)
        scores = rate_sequences_batch(tokens_batch)
        annotations.extend(
            [
                {
                    "score": round(score * 100, 1),
                    "begin": chunk["begin"],
                    "end": chunk["end"],
                }
                for (score, chunk) in zip(scores, batch)
            ]
        )

    return {
        "status": "success",
        "n_chunks": n_chunks,
        "annotations": annotations,
        "elapsed": time.time() - start_time,
    }


@api_v1_bp.errorhandler(404)
def not_found(e):
    """
    Handler for 404 errors.
    """

    return {"status": "error", "details": "endpoint not found"}, 404


@api_v1_bp.errorhandler(400)
def bad_request(e):
    """
    Handler for 400 errors.
    """

    return {"status": "error", "details": "bad request"}, 400


@api_v1_bp.errorhandler(429)
def too_many_requests(e):
    """
    Handler for 429 errors.
    """

    return {"status": "error", "details": "rate limit exceeded"}, 429
