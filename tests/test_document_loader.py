
import pytest
import pymupdf

from app.ingestion.document_loader import (
    load_document,
    load_documents
)


def test_load_text_document(tmp_path):

    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "SecondBrain AI uses RAG.",
        encoding="utf-8"
    )

    documents = load_document(file_path)

    assert len(documents) == 1

    assert documents[0].page_content == (
        "SecondBrain AI uses RAG."
    )

    assert documents[0].metadata["source"] == "sample.txt"


def test_load_pdf_document(tmp_path):

    file_path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "SecondBrain AI PDF extraction test."
        )

        pdf.save(str(file_path))

    documents = load_document(file_path)

    assert len(documents) == 1

    assert "SecondBrain AI" in documents[0].page_content

    assert documents[0].metadata["page"] == 1


def test_missing_document(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_document(tmp_path / "missing.pdf")


def test_unsupported_document(tmp_path):

    file_path = tmp_path / "sample.csv"

    file_path.write_text(
        "name,age",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        load_document(file_path)


def test_empty_document(tmp_path):

    file_path = tmp_path / "empty.txt"

    file_path.write_text("", encoding="utf-8")

    documents = load_document(file_path)

    assert documents == []


def test_load_multiple_documents(tmp_path):

    for index in range(3):

        file_path = tmp_path / f"sample_{index}.txt"

        file_path.write_text(
            f"Document number {index}",
            encoding="utf-8"
        )

    documents = load_documents(tmp_path)

    assert len(documents) == 3
