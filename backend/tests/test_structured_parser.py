from app.services.structured_document_parser import build_structured_document

SAMPLE_OCR = """
--- Page 1 ---
Guidance Office LSPU Entrance Test
Service: LSPU Entrance Tesling
Office: Guidance and Couns?eling Office
Requirements: LOnline Application; Certlied True Copy of Report Card
Steps: 1 Orientation on Entrance Exam Process 2 Examination Monitoring 3 Release of Results
Processing Time: 1-3 Days
Handled By: Guidance Staff
"""


def test_parses_service_card_fields():
    doc = build_structured_document(SAMPLE_OCR)
    labels = [f.label for f in doc.fields]
    assert "Service" in labels
    assert "Office" in labels
    assert "Requirements" in labels
    assert "Steps" in labels

    service = next(f for f in doc.fields if f.label == "Service")
    assert "Entrance" in (service.value or "")

    reqs = next(f for f in doc.fields if f.label == "Requirements")
    assert reqs.field_type == "list"
    assert len(reqs.items) >= 1


def test_formatted_text_has_labels():
    doc = build_structured_document(SAMPLE_OCR)
    assert "Service:" in doc.formatted_text
    assert "Office:" in doc.formatted_text
