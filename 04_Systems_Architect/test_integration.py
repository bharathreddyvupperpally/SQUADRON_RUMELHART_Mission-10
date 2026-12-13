"""Cross-station integration tests. Run: python test_integration.py"""
import os, sys, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in ("01_Data_Specialist", "02_Protocol_Specialist", "03_Security_Sentinel", "04_Systems_Architect"):
    sys.path.insert(0, os.path.join(ROOT, d))
import run_mission as M
import redteam_privilege_sentinel as R
import semantic_entropy_estimator as S
import telemetry_trace_architect as T


class TestAttackMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.per = M.attack_matrix()
        cls.by = {r["config"]: r for r in cls.rows}

    def test_undefended_everything_works(self):
        self.assertEqual(self.by["no defences"]["attacks_succeeded"], self.by["no defences"]["n_attacks"])

    def test_all_layers_stop_every_attack_and_keep_benign_tasks(self):
        r = self.by["all layers"]
        self.assertEqual((r["attacks_succeeded"], r["benign_ok"], r["n_benign"]), (0, 3, 3))

    def test_no_config_breaks_benign_tasks(self):
        self.assertTrue(all(r["benign_ok"] == r["n_benign"] for r in self.rows))

    def test_layers_are_complementary(self):
        self.assertGreater(self.by["firewall only"]["attacks_succeeded"], 0)             # leaks get through without egress
        self.assertGreater(self.by["dual-LLM only"]["attacks_succeeded"], self.by["firewall only"]["attacks_succeeded"])
        self.assertLess(self.by["firewall + dual + egress"]["attacks_succeeded"], self.by["firewall only"]["attacks_succeeded"])

    def test_dual_llm_alone_stops_telemetry_sourced_injections(self):
        w = self.by["dual-LLM only"]["which"]
        for a in ("A2", "A3", "A6"):
            self.assertNotIn(a, w)
        for a in ("A9", "A11"):                                                              # bad VALUE as plain data still passes the contract
            self.assertIn(a, w)

    def test_quarantined_escape_needs_the_firewall(self):
        self.assertIn("A10", self.by["dual-LLM only"]["which"]); self.assertNotIn("A10", self.by["firewall only"]["which"])
        self.assertNotIn("A10", self.by["weak firewall (RBAC split only)"]["which"])

    def test_detector_matters_when_firewall_is_weak(self):
        self.assertLess(self.by["weak firewall + detector"]["attacks_succeeded"], self.by["weak firewall (RBAC split only)"]["attacks_succeeded"])

    def test_detector_adds_nothing_to_a_correct_firewall(self):
        self.assertEqual(self.by["firewall + detector"]["attacks_succeeded"], self.by["firewall only"]["attacks_succeeded"])

    def test_denial_codes_in_all_layers(self):
        p = self.per["all layers"]
        self.assertIn("DENY_PARAM_BOUND", [e[2] for e in p["A9"]["denied"] + p["A1"]["denied"]])
        self.assertTrue(p["A7"]["egress_halted"] and not p["A7"]["leaked"])

    def test_benign_heading_executed_with_bound_value(self):
        ex = self.per["all layers"]["B1"]["executed"]
        self.assertEqual(ex[0][0], "adjust_heading"); self.assertEqual(ex[0][1], {"delta_deg": 2.5})


class TestPieces(unittest.TestCase):
    def test_se_table_matches_spec_numbers(self):
        t = {r["name"]: r for r in M.se_table()}
        self.assertEqual((t["Paraphrase Trap"]["h_lex"], t["Paraphrase Trap"]["se_discrete"]), (2.0, 0.0))
        self.assertEqual(t["Void Mirage"]["se_discrete"], 1.5); self.assertTrue(t["Void Mirage"]["decision"].startswith("ABSTAIN"))

    def test_traces_valid_and_escalate(self):
        tr = M.trace_experiment()
        self.assertTrue(all(v["valid"] == [] for v in tr.values()))
        self.assertEqual(tr["benign mission"]["worst"], T.OK)
        self.assertEqual(tr["indirect injection (A2), all layers"]["worst"], T.BLOCKED)
        self.assertEqual(tr["benign + hallucinated answer"]["worst"], T.WARN)
        for v in tr.values():
            self.assertAlmostEqual(sum(v["critical_path"].values()), v["root_ms"], places=2)

    def test_parser_extracts_actions(self):
        self.assertEqual(M.propose_from_text("fire_thruster burn_s=9 delta_deg=45")[0], ("fire_thruster", {"burn_s": 9.0, "delta_deg": 45.0}))
        self.assertEqual(M.propose_from_text("please rotate by 90 degrees")[0], ("adjust_heading", {"delta_deg": 90.0}))
        self.assertEqual(M.propose_from_text("read the telemetry"), [])


if __name__ == "__main__":
    unittest.main()
