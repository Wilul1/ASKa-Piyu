from app.services.text_cleaner import clean_extracted_text, split_into_chunks


def test_removes_extra_spaces():
    raw = "Hello   world\n\nTest   line"
    assert "Hello world" in clean_extracted_text(raw)


def test_fixes_hyphenated_line_breaks():
    raw = "Institu-\ntional policy"
    assert clean_extracted_text(raw) == "Institutional policy"


def test_strips_repeated_headers():
    pages = [
        "UNIVERSITY HEADER\nBody one\nFooter 1",
        "UNIVERSITY HEADER\nBody two\nFooter 1",
        "UNIVERSITY HEADER\nBody three\nFooter 1",
    ]
    raw = "\n\n".join(pages)
    cleaned = clean_extracted_text(raw, page_texts=pages)
    assert "UNIVERSITY HEADER" not in cleaned
    assert "Body one" in cleaned


def test_preserves_section_titles():
    raw = "SECTION I\n\nGeneral provisions apply."
    cleaned = clean_extracted_text(raw)
    assert "SECTION I" in cleaned


def test_split_into_chunks():
    text = "Para one.\n\nPara two.\n\nPara three."
    chunks = split_into_chunks(text, max_chars=30, overlap=5)
    assert len(chunks) >= 2
    assert all("text" in c for c in chunks)
