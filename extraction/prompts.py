"""
Prompt templates for LLM extraction.

PROMPT_VERSION is saved with every evaluation run. Change it whenever you edit
the prompt, so you can tell which prompt produced which metrics.
"""

import json

from config import settings
from extraction.schemas import SCHEMA_BY_CATEGORY

PROMPT_VERSION = "v1"

EXTRACTION_RULES = """\
Rules:
1. Extract ONLY information explicitly written in the document. Never guess or infer.
2. If a field is not present, set "value" to null, "page" to null and "evidence" to null.
3. "evidence" must be the exact text copied from the document that contains the value.
4. "page" is the number from the nearest "--- Page N ---" marker above the value.
5. Copy values as written (do not reformat dates, names or IDs).
6. If the document shows two different values for the same field, use the first one
   and do not try to decide which is correct.
7. Do not make medical judgements. You are only copying administrative information.
8. Return ONLY a JSON object with exactly the keys listed below. No extra text."""


def describe_fields(category):
    """Build a bullet list of fields from the Pydantic schema descriptions."""
    schema = SCHEMA_BY_CATEGORY[category]
    lines = []
    for name, field_info in schema.model_fields.items():
        lines.append(f'- "{name}": {field_info.description}')
    return "\n".join(lines)


def example_output(category):
    """Show the model the exact JSON shape we want (every field null)."""
    schema = SCHEMA_BY_CATEGORY[category]
    empty = {name: {"value": None, "page": None, "evidence": None} for name in schema.model_fields}
    return json.dumps(empty, indent=2)


def build_extraction_prompt(category, document_text):
    label = settings.CATEGORY_LABELS[category]
    return f"""You extract administrative information from a healthcare document.
The document is a: {label}.

{EXTRACTION_RULES}

Fields to extract:
{describe_fields(category)}

Each field must be an object: {{"value": string or null, "page": integer or null, "evidence": string or null}}

JSON shape (fill in the values you find, keep null for anything not in the document):
{example_output(category)}

Document text:
<<<DOCUMENT
{document_text}
DOCUMENT>>>
"""
