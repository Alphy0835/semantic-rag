"""JSON Schema contracts for every boundary + a tiny dependency-free validator.

We validate model/IO at boundaries (rule 3). Invalid output is fixed by a second
pass or fails loudly — never silently. We avoid the `jsonschema` dependency
(Ponytail rung 4): the subset below is all our contracts use.
"""
from __future__ import annotations

# --- Schemas -----------------------------------------------------------------

CHUNK_SCHEMA = {
    "type": "object",
    "required": ["id", "text", "metadata"],
    "properties": {
        "id": {"type": "string"},
        "text": {"type": "string"},
        "metadata": {
            "type": "object",
            "required": ["doc_id"],
            "properties": {
                "doc_id": {"type": "string"},
                "lang": {"type": "string", "enum": ["ru", "en", "mixed", "unknown"]},
                "chunk_index": {"type": "number"},
                "source": {"type": "string"},
            },
        },
    },
}

RETRIEVAL_RESULT_SCHEMA = {
    "type": "object",
    "required": ["chunk_id", "score", "text"],
    "properties": {
        "chunk_id": {"type": "string"},
        "score": {"type": "number"},
        "text": {"type": "string"},
        "rank": {"type": "number"},
    },
}

ANSWER_SCHEMA = {
    "type": "object",
    "required": ["answer", "citations", "abstained", "lang"],
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
        "abstained": {"type": "boolean"},
        "lang": {"type": "string", "enum": ["ru", "en", "mixed", "unknown"]},
        "conflict": {"type": "boolean"},
        "support": {"type": "array", "items": RETRIEVAL_RESULT_SCHEMA},
    },
}

EVAL_REPORT_SCHEMA = {
    "type": "object",
    "required": ["mode", "recall_at_k", "mrr", "ndcg_at_k", "n_queries"],
    "properties": {
        "mode": {"type": "string", "enum": ["dense", "sparse", "hybrid", "hybrid_rerank"]},
        "recall_at_k": {"type": "number"},
        "mrr": {"type": "number"},
        "ndcg_at_k": {"type": "number"},
        "faithfulness": {"type": "number"},
        "citation_accuracy": {"type": "number"},
        "answer_relevance": {"type": "number"},
        "abstain_correct": {"type": "number"},
        "n_queries": {"type": "number"},
    },
}


# --- Validator (supports: type, required, properties, items, enum, maxLength) -

class SchemaError(ValueError):
    pass


_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "number": (int, float),
    "boolean": bool,
}


def validate(instance, schema, path: str = "$") -> list[str]:
    """Return a list of human-readable errors (empty == valid)."""
    errors: list[str] = []
    t = schema.get("type")
    if t:
        py = _TYPES[t]
        # bool is a subclass of int in Python; keep them distinct.
        if t == "number" and isinstance(instance, bool):
            errors.append(f"{path}: expected number, got boolean")
            return errors
        if not isinstance(instance, py):
            errors.append(f"{path}: expected {t}, got {type(instance).__name__}")
            return errors

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} not in {schema['enum']}")

    if "maxLength" in schema and isinstance(instance, str) and len(instance) > schema["maxLength"]:
        errors.append(f"{path}: length {len(instance)} > maxLength {schema['maxLength']}")

    if t == "object" and isinstance(instance, dict):
        for req in schema.get("required", []):
            if req not in instance:
                errors.append(f"{path}: missing required '{req}'")
        for key, sub in schema.get("properties", {}).items():
            if key in instance:
                errors.extend(validate(instance[key], sub, f"{path}.{key}"))

    if t == "array" and isinstance(instance, list) and "items" in schema:
        for i, item in enumerate(instance):
            errors.extend(validate(item, schema["items"], f"{path}[{i}]"))

    return errors


def validate_or_raise(instance, schema, label: str = "value") -> None:
    errs = validate(instance, schema)
    if errs:
        raise SchemaError(f"{label} failed schema validation:\n  " + "\n  ".join(errs))
