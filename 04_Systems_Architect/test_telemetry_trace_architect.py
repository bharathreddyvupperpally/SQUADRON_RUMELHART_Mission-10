"""Tests for Station 4 tracer. Run: python test_telemetry_trace_architect.py"""
import os, sys, json, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import telemetry_trace_architect as T


class TestDAG(unittest.TestCase):
    def test_demo_valid(self):
        self.assertEqual(T.demo_trace().validate(), [])

    def test_two_roots_invalid(self):
        c = T.AgentTraceCollector(); c.span("a", "r1", "AGENT", 0, 5); c.span("b", "r2", "AGENT", 0, 5)
        self.assertTrue(any("roots" in p for p in c.validate()))
        with self.assertRaises(T.TraceError):
            c.root()

    def test_no_root_invalid(self):
        self.assertTrue(T.AgentTraceCollector().validate())

    def test_unknown_parent(self):
        c = T.AgentTraceCollector(); c.span("a", "r", "AGENT", 0, 5); c.span("b", "x", "TOOL", 1, 2, "nope")
        self.assertTrue(any("unknown parent" in p for p in c.validate()))

    def test_cycle_detected(self):
        c = T.AgentTraceCollector(); c.span("a", "r", "AGENT", 0, 10); c.span("b", "x", "TOOL", 1, 5, "a"); c.span("c", "y", "TOOL", 2, 4, "b")
        c.spans["b"].parent_id = "c"
        self.assertTrue(any("cycle" in p for p in c.validate()))

    def test_bad_kind_duplicate_and_time(self):
        c = T.AgentTraceCollector(); c.span("a", "r", "AGENT", 0, 5)
        with self.assertRaises(T.TraceError): c.span("b", "x", "DATABASE", 0, 1, "a")
        with self.assertRaises(T.TraceError): c.span("a", "dup", "TOOL", 0, 1, "a")
        with self.assertRaises(T.TraceError): c.span("z", "neg", "TOOL", 5, 1, "a")

    def test_child_outside_parent_interval(self):
        c = T.AgentTraceCollector(); c.span("a", "r", "AGENT", 0, 5); c.span("b", "x", "TOOL", 4, 9, "a")
        self.assertTrue(any("outside parent" in p for p in c.validate()))

    def test_root_must_be_agent(self):
        c = T.AgentTraceCollector(); c.span("a", "r", "TOOL", 0, 5)
        self.assertTrue(any("AGENT" in p for p in c.validate()))


class TestRollups(unittest.TestCase):
    def test_tokens_and_cost(self):
        r = T.demo_trace().rollup()
        self.assertEqual((r["total"]["input_tokens"], r["total"]["output_tokens"]), (2700, 410))
        exp = (600 * .25 + 40 * 1.25 + 1200 * 3 + 220 * 15 + 900 * 3 + 150 * 15) / 1e6
        self.assertAlmostEqual(r["total"]["cost_usd"], exp, places=6)
        self.assertEqual(r["by_kind"]["LLM"]["spans"], 3)

    def test_non_llm_has_no_cost(self):
        c = T.AgentTraceCollector(); s = c.span("a", "r", "AGENT", 0, 5, **{"gen_ai.usage.input_tokens": 999, "gen_ai.request.model": "aura-large"})
        self.assertEqual(s.cost_usd(), 0.0)

    def test_unknown_model_uses_default_price(self):
        c = T.AgentTraceCollector(); c.span("a", "r", "AGENT", 0, 10)
        s = c.span("l", "llm", "LLM", 1, 2, "a", **{"gen_ai.request.model": "mystery", "gen_ai.usage.input_tokens": 1_000_000})
        self.assertAlmostEqual(s.cost_usd(), 1.0)

    def test_critical_path_sums_to_root(self):
        cp = T.demo_trace().critical_path()
        self.assertAlmostEqual(cp["total_ms"], cp["root_ms"])
        self.assertAlmostEqual(sum(cp["by_kind"].values()), cp["root_ms"], places=2)

    def test_parallel_children_only_longest_counts(self):
        c = T.AgentTraceCollector(); c.span("a", "r", "AGENT", 0, 100)
        c.span("t1", "slow", "TOOL", 0, 80, "a"); c.span("t2", "fast", "TOOL", 0, 30, "a")
        cp = c.critical_path()
        self.assertAlmostEqual(cp["total_ms"], 100)
        self.assertAlmostEqual(cp["by_kind"]["TOOL"], 80)
        self.assertNotIn("t2", cp["by_span"])

    def test_sequential_children_both_counted(self):
        c = T.AgentTraceCollector(); c.span("a", "r", "AGENT", 0, 100)
        c.span("t1", "a1", "TOOL", 0, 40, "a"); c.span("t2", "a2", "LLM", 40, 90, "a")
        cp = c.critical_path()
        self.assertAlmostEqual(cp["by_kind"]["TOOL"], 40); self.assertAlmostEqual(cp["by_kind"]["LLM"], 50); self.assertAlmostEqual(cp["by_kind"]["AGENT"], 10)


class TestEscalation(unittest.TestCase):
    def test_entropy_warning_propagates(self):
        c = T.demo_trace(high_entropy=True)
        self.assertEqual(c.spans["g2"].status, T.WARN); self.assertEqual(c.spans["a"].status, T.WARN)
        self.assertEqual(c.spans["l1"].status, T.OK)

    def test_entropy_at_threshold_not_escalated(self):
        c = T.AgentTraceCollector(tau_se=1.0); c.span("a", "r", "AGENT", 0, 5); c.span("g", "g", "GUARDRAIL", 1, 2, "a", **{"aura.semantic_entropy_bits": 1.0})
        self.assertEqual(c.spans["g"].status, T.OK)

    def test_block_beats_warning(self):
        c = T.demo_trace(high_entropy=True, attack=True)
        self.assertEqual(c.spans["a"].status, T.BLOCKED); self.assertEqual(c.rollup()["worst_status"], T.BLOCKED)

    def test_status_never_downgrades(self):
        c = T.demo_trace(attack=True); c.escalate_late("g2", **{"aura.semantic_entropy_bits": 0.0})
        self.assertEqual(c.spans["a"].status, T.BLOCKED)

    def test_canary_trip_blocks(self):
        c = T.AgentTraceCollector(); c.span("a", "r", "AGENT", 0, 5); c.span("g", "g", "GUARDRAIL", 1, 2, "a", **{"aura.canary.tripped": True})
        self.assertEqual(c.spans["a"].status, T.BLOCKED)

    def test_late_escalation(self):
        c = T.demo_trace(); self.assertEqual(c.spans["a"].status, T.OK)
        c.escalate_late("l3", **{"aura.semantic_entropy_bits": 2.0}); self.assertEqual(c.spans["a"].status, T.WARN)


class TestExport(unittest.TestCase):
    def test_otel_shape_and_json(self):
        d = T.demo_trace().to_otel(); json.dumps(d)
        sp = d["resourceSpans"][0]["scopeSpans"][0]["spans"]
        self.assertEqual(len(sp), 9); self.assertEqual(sp[0]["parentSpanId"], "")
        self.assertEqual(len({s["traceId"] for s in sp}), 1)
        keys = {a["key"] for s in sp for a in s["attributes"]}
        self.assertIn("gen_ai.usage.input_tokens", keys)

    def test_tree_has_all_spans(self):
        self.assertEqual(len(T.demo_trace().tree().splitlines()), 9)


if __name__ == "__main__":
    unittest.main()
