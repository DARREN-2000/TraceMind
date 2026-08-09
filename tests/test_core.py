"""Core model, ids, redaction and cost tests."""

from __future__ import annotations

import unittest

from tracemind.analysis import cost
from tracemind.core import semconv
from tracemind.core.ids import new_span_id, new_trace_id
from tracemind.core.model import Span, SpanKind, Status, critical_path, span_tree
from tracemind.core.redact import RedactionPolicy, apply, redact_spans


def make_span(**kwargs) -> Span:
    defaults = dict(
        name="test",
        kind=SpanKind.LLM,
        trace_id=new_trace_id(),
        span_id=new_span_id(),
        start_time=1000.0,
        end_time=1001.5,
    )
    defaults.update(kwargs)
    return Span(**defaults)


class TestIds(unittest.TestCase):
    def test_ids_are_hex_and_unique(self) -> None:
        trace_ids = {new_trace_id() for _ in range(1000)}
        self.assertEqual(len(trace_ids), 1000)
        self.assertEqual(len(next(iter(trace_ids))), 32)
        self.assertEqual(len(new_span_id()), 16)
        int(new_span_id(), 16)  # must parse as hex


class TestSpan(unittest.TestCase):
    def test_duration_and_flags(self) -> None:
        span = make_span()
        self.assertAlmostEqual(span.duration_ms, 1500.0)
        self.assertTrue(span.is_root)
        self.assertFalse(span.failed)

    def test_failed_detects_error_status(self) -> None:
        span = make_span(status=Status.ERROR)
        self.assertTrue(span.failed)

    def test_roundtrip_serialization(self) -> None:
        span = make_span(attributes={"a": 1, "b": "two"})
        span.add_event("thing", {"k": "v"})
        restored = Span.from_dict(span.to_dict())
        self.assertEqual(restored.span_id, span.span_id)
        self.assertEqual(restored.attributes, span.attributes)
        self.assertEqual(len(restored.events), 1)

    def test_set_ignores_none(self) -> None:
        span = make_span()
        span.set("x", None)
        self.assertNotIn("x", span.attributes)


class TestTree(unittest.TestCase):
    def _trace(self) -> list:
        trace_id = new_trace_id()
        root = make_span(
            name="root", kind=SpanKind.AGENT, trace_id=trace_id, start_time=0.0, end_time=10.0
        )
        fast = make_span(
            name="fast",
            trace_id=trace_id,
            parent_span_id=root.span_id,
            start_time=0.5,
            end_time=1.0,
        )
        slow = make_span(
            name="slow",
            trace_id=trace_id,
            parent_span_id=root.span_id,
            start_time=1.0,
            end_time=9.0,
        )
        leaf = make_span(
            name="leaf",
            trace_id=trace_id,
            parent_span_id=slow.span_id,
            start_time=1.5,
            end_time=8.0,
        )
        return [root, fast, slow, leaf]

    def test_span_tree_groups_by_parent(self) -> None:
        spans = self._trace()
        tree = span_tree(spans)
        roots = tree[None]
        self.assertEqual([span.name for span in roots], ["root"])
        self.assertEqual([span.name for span in tree[roots[0].span_id]], ["fast", "slow"])

    def test_span_tree_orders_children_by_start_time(self) -> None:
        spans = self._trace()
        children = span_tree(spans)[spans[0].span_id]
        self.assertEqual(children, sorted(children, key=lambda s: s.start_time))

    def test_critical_path_follows_slowest_branch(self) -> None:
        path = [span.name for span in critical_path(self._trace())]
        self.assertEqual(path, ["root", "slow", "leaf"])

    def test_critical_path_of_empty_trace(self) -> None:
        self.assertEqual(critical_path([]), [])

    def test_critical_path_handles_orphan_fragments(self) -> None:
        """Traces arrive out of order; a missing root must not crash the view."""
        trace_id = new_trace_id()
        orphan = make_span(name="orphan", trace_id=trace_id, parent_span_id="deadbeefdeadbeef")
        self.assertEqual([span.name for span in critical_path([orphan])], ["orphan"])


class TestRedaction(unittest.TestCase):
    def test_strict_policy_drops_payloads_but_keeps_a_fingerprint(self) -> None:
        policy = RedactionPolicy.strict()
        result = apply(
            {semconv.LLM_PROMPT: "my email is a@b.com", semconv.LLM_MODEL: "gpt-4o"},
            policy,
        )
        self.assertNotIn(semconv.LLM_PROMPT, result)
        self.assertIn(f"{semconv.LLM_PROMPT}.sha256_16", result)
        self.assertEqual(result[semconv.LLM_MODEL], "gpt-4o")

    def test_fingerprints_are_stable_and_distinct(self) -> None:
        policy = RedactionPolicy.strict()
        key = f"{semconv.LLM_PROMPT}.sha256_16"
        first = apply({semconv.LLM_PROMPT: "same text"}, policy)[key]
        second = apply({semconv.LLM_PROMPT: "same text"}, policy)[key]
        third = apply({semconv.LLM_PROMPT: "other text"}, policy)[key]
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)

    def test_off_policy_is_a_noop(self) -> None:
        text = "card 4111 1111 1111 1111"
        self.assertEqual(apply({"note": text}, RedactionPolicy.off())["note"], text)

    def test_email_and_card_patterns_are_masked(self) -> None:
        result = apply({"note": "contact bob@example.com or 4111111111111111"}, RedactionPolicy())
        self.assertNotIn("bob@example.com", result["note"])
        self.assertNotIn("4111111111111111", result["note"])
        self.assertIn(semconv.REDACTED_FIELDS, result)

    def test_denied_keys_are_dropped_entirely(self) -> None:
        result = apply({"authorization": "Bearer sk-abc", "keep": "me"}, RedactionPolicy())
        self.assertNotIn("authorization", result)
        self.assertEqual(result["keep"], "me")

    def test_nested_structures_are_scrubbed(self) -> None:
        result = apply({"payload": {"user": {"email": "deep@example.com"}}}, RedactionPolicy())
        self.assertNotIn("deep@example.com", repr(result))

    def test_redaction_never_raises_on_hostile_input(self) -> None:
        class Exploding:
            def __repr__(self) -> str:
                raise RuntimeError("boom")

        apply({"bad": Exploding()}, RedactionPolicy.strict())  # must not raise

    def test_redact_spans_mutates_in_place(self) -> None:
        span = make_span(attributes={"note": "reach me at a@b.com"})
        redact_spans([span], RedactionPolicy())
        self.assertNotIn("a@b.com", str(span.attributes["note"]))


class TestCost(unittest.TestCase):
    def test_known_model_pricing_is_positive(self) -> None:
        self.assertGreater(cost.estimate_cost("gpt-4o", 1000, 1000), 0.0)

    def test_cheaper_model_costs_less(self) -> None:
        self.assertLess(
            cost.estimate_cost("gpt-4o-mini", 10000, 1000),
            cost.estimate_cost("gpt-4o", 10000, 1000),
        )

    def test_unknown_model_returns_zero_not_an_exception(self) -> None:
        self.assertIsNone(cost.estimate_cost("totally-made-up-model", 100, 100))

    def test_model_name_normalization(self) -> None:
        base = cost.estimate_cost("gpt-4o", 1000, 500)
        self.assertAlmostEqual(cost.estimate_cost("openai/gpt-4o-2024-08-06", 1000, 500), base)

    def test_approx_tokens_scales_with_length(self) -> None:
        self.assertGreater(cost.approx_tokens("x" * 400), cost.approx_tokens("x" * 40))

    def test_price_span_sets_cost_attribute(self) -> None:
        span = make_span(
            attributes={
                semconv.LLM_MODEL: "gpt-4o",
                semconv.LLM_INPUT_TOKENS: 1000,
                semconv.LLM_OUTPUT_TOKENS: 500,
            }
        )
        cost.price_span(span)
        self.assertGreater(float(span.get(semconv.COST_USD) or 0), 0.0)

    def test_roll_up_totals(self) -> None:
        spans = [
            make_span(
                attributes={
                    semconv.LLM_MODEL: "gpt-4o",
                    semconv.LLM_INPUT_TOKENS: 100,
                    semconv.LLM_OUTPUT_TOKENS: 50,
                    semconv.COST_USD: 0.01,
                    semconv.COST_SOURCE: "provider",
                }
            ),
            make_span(
                attributes={
                    semconv.LLM_MODEL: "gpt-4o",
                    semconv.LLM_INPUT_TOKENS: 200,
                    semconv.LLM_OUTPUT_TOKENS: 25,
                    semconv.COST_USD: 0.02,
                    semconv.COST_SOURCE: "provider",
                }
            ),
        ]
        totals = cost.roll_up(spans)
        self.assertEqual(totals["input_tokens"], 300)
        self.assertEqual(totals["output_tokens"], 75)
        self.assertAlmostEqual(totals["cost_usd"], 0.03)


if __name__ == "__main__":
    unittest.main()
