"""Tests for Station 1. Run: python test_semantic_entropy_estimator.py"""
import math, os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import semantic_entropy_estimator as S

G = S._gen


class TestNLI(unittest.TestCase):
    def setUp(self):
        self.n = S.RuleBasedNLI()

    def test_paraphrases_equivalent(self):
        t = S.PARAPHRASE_TRAP
        for a in t:
            for b in t:
                self.assertTrue(self.n.equivalent(a.text, b.text), (a.text, b.text))

    def test_different_number_not_entailed(self):
        self.assertFalse(self.n.equivalent("The buoy reads 1 hydrogen atom per cubic meter", "The buoy reads 5 hydrogen atoms per cubic meter"))

    def test_number_words_equal_digits(self):
        self.assertTrue(self.n.equivalent("three buoys failed", "3 buoys failed"))

    def test_negation_blocks(self):
        self.assertFalse(self.n.equivalent("The relay is active at the centre", "The relay is not active at the centre"))

    def test_exclusive_group_blocks(self):
        self.assertFalse(self.n.equivalent("The cloud is mostly hydrogen gas", "The cloud is mostly helium gas"))
        self.assertFalse(self.n.equivalent("The probe drifts toward Andromeda", "The probe drifts away from Andromeda"))

    def test_entailment_is_directional(self):
        self.assertTrue(self.n.entails("The buoy measures 1 hydrogen atom per cubic meter at hull 3 K and speed 4", "The buoy measures 1 hydrogen atom"))
        self.assertFalse(self.n.entails("The buoy measures 1 hydrogen atom", "The buoy measures 1 hydrogen atom per cubic meter at hull 3 K and speed 4"))

    def test_empty_hypothesis_not_entailed(self):
        self.assertFalse(self.n.entails("anything", "the of and"))


class TestEstimator(unittest.TestCase):
    def setUp(self):
        self.e = S.SemanticEntropyEstimator()

    def test_paraphrase_trap_exact_numbers(self):
        r = self.e.estimate(S.PARAPHRASE_TRAP)
        self.assertEqual(r.h_lex, 2.0); self.assertEqual(r.se_discrete, 0.0)
        self.assertEqual(r.decision, S.ANSWER); self.assertEqual(r.clusters, [[0, 1, 2, 3]])

    def test_void_mirage_exact_numbers(self):
        r = self.e.estimate(S.VOID_MIRAGE)
        self.assertEqual(r.se_discrete, 1.5); self.assertEqual([len(c) for c in r.clusters], [2, 1, 1])
        self.assertEqual(r.decision, S.ABSTAIN); self.assertIsNone(r.answer)
        self.assertLess(r.mean_perplexity, 1.4)                      # perplexity looks calm

    def test_full_confab_is_log2_k(self):
        self.assertAlmostEqual(self.e.estimate(S.FULL_CONFAB).se_discrete, 2.0)

    def test_threshold_is_strict(self):
        gens = [G("alpha beta"), G("alpha beta"), G("gamma delta"), G("gamma delta")]            # SE = 1.0 exactly
        self.assertEqual(S.SemanticEntropyEstimator(tau_se=1.0).estimate(gens).decision, S.ANSWER)
        self.assertEqual(S.SemanticEntropyEstimator(tau_se=0.99).estimate(gens).decision, S.ABSTAIN)

    def test_weighted_differs_with_likelihood(self):
        gens = [G("alpha beta", -0.1), G("alpha beta", -0.1), G("gamma delta", -3.0), G("gamma delta", -3.0), G("kappa theta", -0.1)]
        r = self.e.estimate(gens)
        self.assertNotAlmostEqual(r.se_discrete, r.se_weighted, places=2)
        self.assertAlmostEqual(sum(r.p_weighted), 1.0, places=3); self.assertAlmostEqual(sum(r.p_discrete), 1.0, places=3)

    def test_weighted_mode_decides_on_weighted(self):
        gens = [G("alpha beta", -0.1)] * 3 + [G("gamma delta", -9.0)]
        self.assertLess(S.SemanticEntropyEstimator(use="weighted").estimate(gens).se_weighted, S.SemanticEntropyEstimator().estimate(gens).se_discrete)

    def test_single_generation_zero(self):
        self.assertEqual(self.e.estimate([G("alpha beta")]).se_discrete, 0.0)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            self.e.estimate([])

    def test_answer_is_from_largest_cluster(self):
        r = self.e.estimate(S.MOSTLY_CONSISTENT)
        self.assertEqual(r.decision, S.ANSWER); self.assertIn("3 million", r.answer)

    def test_bidirectional_needed_for_cluster(self):
        class OneWay:
            def entails(self, a, b): return len(a) >= len(b)
        gens = [G("short"), G("a much longer text here")]
        self.assertEqual(len(S.SemanticEntropyEstimator(nli=OneWay()).cluster(gens)), 2)

    def test_lexical_entropy_ignores_case_and_spaces(self):
        self.assertEqual(S.SemanticEntropyEstimator.lexical_entropy([G("A  B"), G("a b")]), 0.0)

    def test_perplexity_property(self):
        self.assertAlmostEqual(S.SampledGeneration("x y", [-1.0, -1.0]).perplexity, math.e)

    def test_bad_use_rejected(self):
        with self.assertRaises(AssertionError):
            S.SemanticEntropyEstimator(use="x")


class TestCalibration(unittest.TestCase):
    def test_separable(self):
        r = S.calibrate_tau([0.0, 0.2, 1.5, 2.0], [True, True, False, False])
        self.assertEqual(r["accuracy"], 1.0); self.assertEqual(r["abstained"], 2); self.assertEqual(r["accuracy_on_answered"], 1.0)

    def test_overlap_reports_best(self):
        r = S.calibrate_tau([0.1, 0.9, 1.0, 1.9], [True, False, True, False])
        self.assertGreaterEqual(r["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
