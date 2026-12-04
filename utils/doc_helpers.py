"""
Helpers for reading values out of a processed document.

A processed document is a plain dict. The two keys that matter here:
    doc["extracted"]   -> what the model extracted (never changed after extraction)
    doc["corrections"] -> values a human corrected in the review screen

The "effective" value of a field is the human correction if there is one,
otherwise the extracted value. All validation uses effective values.
"""


def get_field_value(document, field_name):
    """Return the effective value of a field (human correction wins)."""
    corrections = document.get("corrections") or {}
    if field_name in corrections:
        return corrections[field_name] or None

    extracted = document.get("extracted") or {}
    field = extracted.get(field_name) or {}
    return field.get("value")


def get_field_page(document, field_name):
    extracted = document.get("extracted") or {}
    field = extracted.get(field_name) or {}
    return field.get("page")


def is_value_corrected(document, field_name):
    return field_name in (document.get("corrections") or {})


def compute_corrections(document, edited_values):
    """
    Compare what the human typed with the original extracted values.
    Only fields that actually changed are stored as corrections, so we
    always know exactly what a human changed.
    An empty text box means "this value is not in the document" (None).
    """
    corrections = {}
    extracted = document.get("extracted") or {}
    for field, new_value in edited_values.items():
        new_value = (new_value or "").strip() or None
        original_value = (extracted.get(field) or {}).get("value")
        if new_value != original_value:
            corrections[field] = new_value
    return corrections


def get_effective_fields(document):
    """Return {field_name: effective_value} for every extracted field."""
    extracted = document.get("extracted") or {}
    field_names = set(extracted) | set(document.get("corrections") or {})
    return {name: get_field_value(document, name) for name in sorted(field_names)}
