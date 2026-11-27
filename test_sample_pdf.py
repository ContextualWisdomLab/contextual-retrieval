"""Regression checks using the original PDF supplied separately."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pypdf import PdfWriter
import Contextual_Retrieval as m

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp, patch.object(m, "_post_json", side_effect=AssertionError("network")):
        root = Path(tmp)
        a, b, rotated = root/"a"/"same.pdf", root/"b"/"same.pdf", root/"rotated.pdf"
        for target in (a, b):
            target.parent.mkdir()
        def write(dest, pages, rotation=0):
            w = PdfWriter()
            w.append(args.pdf, pages=pages)
            if rotation:
                w.pages[0].rotate(rotation)
            w.write(dest)
        write(a, [0,1,2])
        write(b, [1,2,3])
        a_units, b_units = map(m.load_pdf_documents, (a,b))
        assert {u.doc_id for u in a_units}.isdisjoint(u.doc_id for u in b_units)
        pipe = m.ContextualRetrievalPipeline()
        pipe.index_documents(a_units+b_units)
        before_b = {c.chunk_id for c in pipe.chunks if c.source_id == b_units[0].source_id}
        write(a, [0])
        shorter = m.load_pdf_documents(a)
        pipe.index_documents(shorter)
        assert {c.metadata["page"] for c in pipe.chunks if c.source_id == a_units[0].source_id} == {1}
        assert {c.chunk_id for c in pipe.chunks if c.source_id == b_units[0].source_id} == before_b
        write(rotated, [1], 90)
        prose = m.load_pdf_documents(rotated)
        assert "54,195" in prose[0].parent_content
        whole = m.load_pdf_documents(args.pdf)
        parent = whole[0].parent_content
        assert all(u.parent_content is parent for u in whole)
        assert "54,195" in parent and "21.21%" in parent
        rows = [u for u in whole if u.metadata.get("table") == "Table 5"]
        assert len(rows) == 32 and len({u.metadata["page"] for u in rows}) > 1
        print(f"PDF fixture PASS: {len(whole)} units, {len(rows)} Table 5 rows, "
              f"{len(prose)} rotated prose units. Same-name collision and same-path revision eviction PASS.")

if __name__ == "__main__":
    main()
