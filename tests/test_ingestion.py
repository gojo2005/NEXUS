"""
This file tests the document ingestion pipeline of NEXUS.
It creates a controlled PDF containing text and a table,
indexes it and verifies that Hybrid RAG retrieves its content.
"""

from uuid import uuid4

import pymupdf

from app.ingestion.pipeline import ingest_pdf

from app.rag.hybrid_retriever import retrieve_hybrid

from app.rag.vector_store import delete_workspace_vectors

from app.storage.file_storage import delete_document_files


def test_pdf_ingestion(tmp_path):
    """Verify native text and structured table ingestion."""

    workspace_id = str(uuid4())

    document_id = str(uuid4())

    pdf_path = tmp_path / "research_sample.pdf"

    # ==========================================
    # Create a controlled test PDF
    # ==========================================

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (50, 50),
            "Transformer Research",
            fontsize=18
        )

        page.insert_textbox(
            pymupdf.Rect(50, 80, 550, 170),
            (
                "Transformers use self-attention to "
                "capture relationships between tokens. "
                "Multi-head attention allows the model "
                "to learn different representations."
            ),
            fontsize=12
        )

        # Create a simple bordered table
        rows = [
            ["Model", "Accuracy", "Latency"],
            ["BERT", "91.2%", "120 ms"],
            ["RoBERTa", "93.5%", "150 ms"],
            ["DistilBERT", "89.8%", "65 ms"]
        ]

        x_start = 50
        y_start = 200
        cell_width = 150
        cell_height = 35

        for row_index, row in enumerate(rows):

            for column_index, value in enumerate(row):

                x = x_start + column_index * cell_width

                y = y_start + row_index * cell_height

                rectangle = pymupdf.Rect(
                    x,
                    y,
                    x + cell_width,
                    y + cell_height
                )

                page.draw_rect(
                    rectangle,
                    color=(0, 0, 0),
                    width=1
                )

                page.insert_text(
                    (x + 8, y + 22),
                    value,
                    fontsize=11
                )

        pdf.save(str(pdf_path))

    try:

        # ==========================================
        # Execute ingestion
        # ==========================================

        result = ingest_pdf(
            file_path=pdf_path,
            document_id=document_id,
            workspace_id=workspace_id,
            filename="research_sample.pdf",
            enable_ocr=False,
            enable_vision=False
        )

        print("\nIngestion result:")

        print(result)

        assert result["total_pages"] == 1

        assert result["total_chunks"] > 0

        assert result["modalities"].get("text", 0) > 0

        assert result["modalities"].get("table", 0) > 0

        # ==========================================
        # Execute Hybrid RAG
        # ==========================================

        results = retrieve_hybrid(
            query="What is the accuracy of RoBERTa?",
            workspace_id=workspace_id,
            top_k=5
        )

        print("\nRetrieved evidence:")

        for item in results:

            print(
                item["modality"],
                item["page"],
                item["text"]
            )

        assert results

        assert any(
            "93.5%" in item["text"]
            and item["modality"] == "table"
            for item in results
        )

        print(
            "\nPDF ingestion integration test passed!"
        )

    finally:

        delete_workspace_vectors(workspace_id)

        delete_document_files(document_id)