import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import Contextual_Retrieval as m

class IntegrationTests(unittest.TestCase):
    def test_both_indexes_get_context_and_original_stays_separate(self):
        captured = []
        class C(m.BaseContextualizer):
            def situate_chunk(self, doc, chunk):
                captured.append((doc.parent_content, chunk))
                return "uniqueanchor"
        class E(m.LocalHashEmbedder):
            def embed(self, texts, input_type="document"):
                if input_type == "document":
                    self.inputs = texts[:]
                return super().embed(texts, input_type)
        e = E()
        p = m.ContextualRetrievalPipeline(contextualizer=C(), embedder=e)
        p.index_documents([m.Document("a","one",source_id="s",parent_content="one two"),
                           m.Document("b","two",source_id="s",parent_content="one two")])
        self.assertEqual(captured, [("one two","one"),("one two","two")])
        self.assertEqual(e.inputs, ["uniqueanchor\n\none", "uniqueanchor\n\ntwo"])
        self.assertEqual(len(p.bm25.search("uniqueanchor", top_n=2)),2)
        self.assertEqual([c.original_content for c in p.chunks],["one","two"])

    def test_source_revision_evicts_removed_units(self):
        p = m.ContextualRetrievalPipeline()
        p.index_documents([m.Document("a","old",source_id="s"),
                           m.Document("b","deleted",source_id="s"),
                           m.Document("c","other",source_id="t")])
        p.index_documents([m.Document("a","new",source_id="s")])
        self.assertEqual({c.original_content for c in p.chunks},{"new","other"})
        self.assertFalse(p.bm25.search("deleted"))

    def test_epub_spine_order_and_local_file_identity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = root / "same.epub"
            with zipfile.ZipFile(f,"w") as z:
                z.writestr("META-INF/container.xml",'<container><rootfiles><rootfile full-path="OPS/book.opf"/></rootfiles></container>')
                z.writestr("OPS/book.opf",'<package><manifest><item id="a" href="a.xhtml" media-type="application/xhtml+xml"/><item id="b" href="b.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="b"/><itemref idref="a"/></spine></package>')
                z.writestr("OPS/a.xhtml","<html><body><p>second text</p></body></html>")
                z.writestr("OPS/b.xhtml","<html><body><p>first text</p><script>not readable</script></body></html>")
            other = root / "other" / f.name
            other.parent.mkdir()
            other.write_bytes(f.read_bytes())
            a,b=m.load_epub_documents(f),m.load_epub_documents(other)
            self.assertEqual([x.content for x in a],["first text","second text"])
            self.assertEqual(a[0].parent_content,"first text\n\nsecond text")
            self.assertEqual(a[0].source_id,a[1].source_id)
            self.assertNotEqual(a[0].source_id,b[0].source_id)

    def test_cloud_prefix_stable_and_cache_usage_accounted_for(self):
        c = m.AnthropicContextualizer(api_key="test-only")
        stub = [{"content":[{"type":"text","text":"first context"}],"usage":{"cache_creation_input_tokens":4096}},
                {"content":[{"type":"text","text":"second context"}],"usage":{"cache_read_input_tokens":4096}}]
        with patch.object(m,"_post_json",side_effect=stub) as net:
            for k in ["one","two"]:
                c.situate_chunk(m.Document(k,k,parent_content="full source"),k)
        blocks = [call.args[1]["messages"][0]["content"] for call in net.call_args_list]
        self.assertEqual(blocks[0][0],blocks[1][0])
        self.assertIn("full source",blocks[0][0]["text"])
        self.assertNotEqual(blocks[0][1],blocks[1][1])
        self.assertEqual(c.cache_usage["cache_read_input_tokens"],4096)

if __name__ == "__main__":
    unittest.main()
