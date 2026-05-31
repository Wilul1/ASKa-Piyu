"""
Parse cleaned/OCR text into dynamic institutional fields (Service, Office, etc.).

Works for LSPU-style service cards and similar policy layouts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# Canonical field order for display (unknown fields appended after)
_FIELD_ORDER = [
    "Service",
    "Office",
    "Requirements",
    "Steps",
    "Processing Time",
    "Handled By",
]

# Label aliases → canonical name (lowercase keys)
_LABEL_ALIASES: dict[str, str] = {
    "service": "Service",
    "office": "Office",
    "division": "Office",
    "requirements": "Requirements",
    "requirement": "Requirements",
    "checklist requirements": "Requirements",
    "documents required": "Requirements",
    "steps": "Steps",
    "steps to follow": "Steps",
    "procedure": "Steps",
    "processing time": "Processing Time",
    "processing time / duration": "Processing Time",
    "duration": "Processing Time",
    "handled by": "Handled By",
    "person in charge": "Handled By",
    "in charge": "Handled By",
}

# OCR typo fixes (pattern → replacement), applied before parsing
_OCR_FIXES: list[tuple[str, str]] = [
    (r"\bTesling\b", "Testing"),
    (r"\bOltico\b", "Office"),
    (r"\bDivieion\b", "Division"),
    (r"\bClassifcaton\b", "Classification"),
    (r"\bTransacuont\b", "Transaction"),
    (r"\bLOnline\b", "Online"),
    (r"\bAcmission\b", "Admission"),
    (r"\bCertlied\b", "Certified"),
    (r"\bCHECKUISTOE\b", "CHECKLIST"),
    (r"\bREQUIRET\b", "REQUIREMENTS"),
    (r"\bEntrance\s+Tes\b", "Entrance Test"),
    (r"\bLSPU\s+Entrance\s+Tes\b", "LSPU Entrance Test"),
    (r"\bhrand\b", "hours and"),
    (r"\bCouns?eling\b", "Counseling"),
    (r"\bGuidance\s+and\s+Couns?eling\b", "Guidance and Counseling"),
    (r"\s{2,}", " "),
]

# Regex to find field labels in noisy OCR text
_LABEL_PATTERN = re.compile(
    r"(?i)\b("
    r"Service|Office|Division|Requirements?|Checklist\s+Requirements?|"
    r"Documents\s+Required|Steps(?:\s+to\s+Follow)?|Procedure|"
    r"Processing\s+Time(?:\s*/\s*Duration)?|Duration|"
    r"Handled\s+By|Person\s+in\s+Charge"
    r")\s*:?\s*"
)


@dataclass
class DocumentField:
    label: str
    field_type: str  # "text" | "list"
    value: str | None = None
    items: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d: dict = {"label": self.label, "field_type": self.field_type}
        if self.field_type == "list":
            d["items"] = self.items
        else:
            d["value"] = self.value or ""
        return d


@dataclass
class StructuredDocument:
    fields: list[DocumentField]
    formatted_text: str

    def to_dict(self) -> dict:
        return {
            "fields": [f.to_dict() for f in self.fields],
            "formatted_text": self.formatted_text,
        }


def build_structured_document(text: str) -> StructuredDocument:
    """Turn raw/cleaned extraction into dynamic fields + formatted display text."""
    if not text or not text.strip():
        return StructuredDocument(fields=[], formatted_text="")

    normalized = _apply_ocr_fixes(text)
    normalized = _strip_page_markers(normalized)
    normalized = _insert_label_line_breaks(normalized)
    normalized = _collapse_noise(normalized)

    raw_fields = _extract_fields(normalized)
    fields = _dedupe_and_order(raw_fields)
    formatted = _format_for_display(fields)

    return StructuredDocument(fields=fields, formatted_text=formatted)


def _apply_ocr_fixes(text: str) -> str:
    for pattern, replacement in _OCR_FIXES:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def _strip_page_markers(text: str) -> str:
    return re.sub(r"---\s*Page\s+\d+\s*---\s*", "\n", text, flags=re.IGNORECASE)


def _insert_label_line_breaks(text: str) -> str:
    """Ensure each known label starts on its own line."""
    return _LABEL_PATTERN.sub(lambda m: f"\n\n{_canonical_label(m.group(1))}: ", text)


def _canonical_label(raw: str) -> str:
    key = re.sub(r"\s+", " ", raw.strip().lower())
    key = key.replace(":", "")
    return _LABEL_ALIASES.get(key, raw.strip().title())


def _collapse_noise(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Drop very short noise-only lines
    lines = []
    for line in text.split("\n"):
        s = line.strip()
        if len(s) <= 2 and not s.isalnum():
            continue
        lines.append(s)
    return "\n".join(lines).strip()


_LINE_LABEL = re.compile(
    r"^(Service|Office|Division|Requirements?|Checklist\s+Requirements?|"
    r"Documents\s+Required|Steps(?:\s+to\s+Follow)?|Procedure|"
    r"Processing\s+Time(?:\s*/\s*Duration)?|Duration|"
    r"Handled\s+By|Person\s+in\s+Charge)\s*:\s*(.*)$",
    re.IGNORECASE,
)


def _extract_fields(text: str) -> list[DocumentField]:
    fields: list[DocumentField] = []
    current_label: str | None = None
    current_lines: list[str] = []

    def flush():
        nonlocal current_label, current_lines
        if current_label and current_lines:
            body = "\n".join(current_lines)
            fields.append(_parse_field_body(current_label, body))
        current_label = None
        current_lines = []

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        match = _LINE_LABEL.match(line)
        if match:
            flush()
            current_label = _canonical_label(match.group(1))
            rest = match.group(2).strip()
            current_lines = [rest] if rest else []
        elif current_label:
            current_lines.append(line)

    flush()

    if not fields:
        return _fallback_single_block(text)
    return fields


def _parse_field_body(label: str, body: str) -> DocumentField:
    if label in ("Requirements", "Steps"):
        items = _parse_list_items(body)
        if items:
            return DocumentField(label=label, field_type="list", items=items)
    # Processing time often short
    value = _clean_value(body)
    return DocumentField(label=label, field_type="text", value=value)


def _parse_list_items(body: str) -> list[str]:
    items: list[str] = []
    for line in re.split(r"[\n;]+", body):
        line = line.strip()
        if not line or len(line) < 3:
            continue
        line = re.sub(r"^[\d]+[\.\)\:]?\s*", "", line)
        line = re.sub(r"^[•\-\*●oO]\s*", "", line)
        line = _apply_ocr_fixes(line).strip(" ,.")
        if len(line) >= 3:
            items.append(line)

    if not items and body.strip():
        # Try numbered fragments in one line: "1. Foo 2. Bar"
        numbered = re.findall(r"(?:\d+[\.\)]\s*)([^0-9]+?)(?=\s*\d+[\.\)]|\s*$)", body)
        if numbered:
            items = [_apply_ocr_fixes(x.strip()) for x in numbered if len(x.strip()) >= 3]

    return _dedupe_items(items)


def _dedupe_items(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _clean_value(body: str) -> str:
    lines = [ln.strip() for ln in body.split("\n") if ln.strip()]
    value = " ".join(_apply_ocr_fixes(ln) for ln in lines)
    value = re.sub(r"\s+", " ", value).strip()
    # Trim trailing label bleed
    value = _LABEL_PATTERN.sub("", value).strip()
    return value


def _fallback_single_block(text: str) -> list[DocumentField]:
    """If no labels detected, return one Summary field."""
    cleaned = _clean_value(text)
    if not cleaned:
        return []
    return [DocumentField(label="Summary", field_type="text", value=cleaned)]


def _dedupe_and_order(fields: list[DocumentField]) -> list[DocumentField]:
    by_label: dict[str, DocumentField] = {}
    extras: list[DocumentField] = []

    for f in fields:
        if f.label in by_label:
            # Merge list items
            existing = by_label[f.label]
            if f.field_type == "list" and existing.field_type == "list":
                existing.items.extend(x for x in f.items if x not in existing.items)
            continue
        by_label[f.label] = f

    ordered: list[DocumentField] = []
    for label in _FIELD_ORDER:
        if label in by_label:
            ordered.append(by_label.pop(label))
    ordered.extend(by_label.values())
    ordered.extend(extras)
    return ordered


def _format_for_display(fields: list[DocumentField]) -> str:
    """Plain-text version used for ChromaDB indexing."""
    blocks: list[str] = []
    for f in fields:
        blocks.append(f"{f.label}:")
        if f.field_type == "list":
            for i, item in enumerate(f.items, 1):
                prefix = f"{i}." if f.label == "Steps" else "•"
                blocks.append(f"  {prefix} {item}")
        else:
            blocks.append(f"  {f.value or ''}")
        blocks.append("")
    return "\n".join(blocks).strip()
