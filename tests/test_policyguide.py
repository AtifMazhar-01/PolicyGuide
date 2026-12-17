import unittest
from unittest.mock import patch, Mock
import json
from src.indexing import load_policy, catalog, build
from src.rag_pipeline import ask_policy, validate_answer
from llm_client import Gemini, GeminiError
from src.retrieval import retrieve
from src.refinement import refine_context
from langchain_core.documents import Document


class Integration(unittest.TestCase):
    def test_real_scoped_search(self):
        count = 0
        for key in catalog():
            idx = load_policy(key)
            count += idx.pages
            for mode in ("dense", "keyword", "hybrid"):
                parents, children = retrieve(idx, ["free look period"], mode)
                self.assertTrue(parents and children)
                self.assertTrue(
                    all(
                        d.metadata["uin"] == idx.meta["uin"] for d in parents + children
                    )
                )
        self.assertEqual(count, 238)

    def test_low_score(self):
        self.assertEqual(
            refine_context(
                [Document(page_content="unrelated", metadata={"rerank_score": -99})]
            ),
            [],
        )

    def test_no_matching_passage(self):
        result = ask_policy(load_policy("OptimaSecure"), "Who won the football match?")
        self.assertFalse(result["refs"])

    def test_boundary(self):
        result = ask_policy(
            load_policy("EasyHealth"),
            "What is the waiting period for pre-existing diseases?",
        )
        self.assertTrue(
            any(r["page"] == 24 and r["end_page"] == 25 for r in result["refs"])
        )

    def test_private_upload(self):
        idx = build(
            b"Test document with a waiting period for claims.",
            {"filename": "sample.txt"},
        )
        self.assertEqual(idx.pages, 1)
        self.assertEqual(len(idx.children), 1)

    def test_bad_sources(self):
        for ids in [[], [0], [3], [True]]:
            with self.assertRaises(GeminiError):
                validate_answer(
                    dict(
                        status="Information",
                        findings=[dict(label="Answer", text="test", sources=ids)],
                    ),
                    2,
                )

    @patch("llm_client.requests.post")
    def test_gemini_json(self, post):
        def reply(obj):
            return Mock(
                status_code=200,
                json=lambda: {
                    "candidates": [{"content": {"parts": [{"text": json.dumps(obj)}]}}]
                },
            )

        post.side_effect = [
            reply(["Free look period", "Policy cancellation free look period"]),
            reply(
                {
                    "status": "Information",
                    "findings": [dict(label="Rule", text="Demo", sources=[1])],
                }
            ),
        ]
        result = ask_policy(
            load_policy("OptimaSecure"),
            "How long is the free look period?",
            Gemini("fake", "gemini-test"),
        )
        self.assertEqual(result["answer"]["findings"][0]["sources"], [1])
        self.assertEqual(post.call_count, 2)

    @patch("llm_client.requests.post")
    def test_quota_fallback(self, post):
        post.return_value = Mock(status_code=429)
        result = ask_policy(
            load_policy("OptimaSecure"),
            "How long is the free look period?",
            Gemini("fake", "gemini-test"),
        )
        self.assertTrue(result["refs"] and result["warnings"])
        self.assertIsNone(result["answer"])
