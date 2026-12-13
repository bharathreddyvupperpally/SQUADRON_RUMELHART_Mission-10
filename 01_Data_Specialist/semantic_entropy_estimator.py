"""semantic_entropy_estimator.py - Station 1 (Data & Payload Specialist), SEC-10-VOID
Semantic Entropy (Farquhar et al., Nature 2024) with bidirectional-entailment clustering.

SampledGeneration          one sampled answer + its per-token log-probabilities.
RuleBasedNLI               deterministic stand-in for an NLI model: A entails B when >= 80% of B's content tokens (after number-word,
                           unit and synonym normalisation, hedge words removed) occur in A, no number in B is missing from A,
                           negation parity matches and A and B do not pick different members of an exclusive group (elements,
                           directions, states ...). Any model with .entails(a, b) -> bool can be plugged in instead.
SemanticEntropyEstimator   clusters K generations into meaning classes (a joins a cluster only if it and the cluster's first member
                           entail each other), then
                             SE_discrete = -sum p_c log2 p_c,  p_c = |C|/K
                             SE_weighted = same with p_c = sum_i w_i / sum w,  w_i = exp(mean token log-prob)  (length-normalised)
                           and compares with naive lexical entropy H_lex over exact strings and with mean perplexity. It abstains with
                           ABSTAIN_HIGH_SEMANTIC_ENTROPY when SE > tau_SE (strictly).
Limits: the NLI stand-in is lexical and the lexicons are hand-written; K is small; tau_SE should be calibrated on labelled data
(calibrate_tau does this, but the demo labels are synthetic). Standard library only.   Run: python semantic_entropy_estimator.py
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ANSWER, ABSTAIN = "ANSWER", "ABSTAIN_HIGH_SEMANTIC_ENTROPY"
TAU_SE = 1.0

NUM_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "a": None, "an": None}
STOP = set("the a an of in on at to for from by with and or is are was were be been it its this that there here per each every what which who whom where when how does do did as into than then also some any".split())
HEDGE = set("about roughly approximately around nearly almost near circa estimated approx".split())
SYNONYM = {"metre": "meter", "metres": "meter", "meters": "meter", "m3": "cubic_meter", "h": "hydrogen", "atoms": "atom", "measured": "measure", "measures": "measure",
           "measuring": "measure", "reads": "measure", "reading": "measure", "recorded": "measure", "center": "centre", "middle": "centre", "core": "centre",
           "lies": "be", "sits": "be", "located": "be", "found": "be", "exists": "be", "lie": "be", "sit": "be", "stars": "star", "galaxies": "galaxy",
           "filaments": "filament", "holes": "hole", "relays": "relay", "stations": "station", "buoys": "buoy"}
NEGATION = {"not", "no", "never", "none", "cannot", "isnt", "arent", "without", "neither"}
EXCLUSIVE_GROUPS = [
    {"hydrogen", "helium", "oxygen", "carbon", "iron", "neon"},
    {"toward", "towards", "away"}, {"stable", "unstable", "dormant", "active", "collapsing"},
    {"filament", "hole", "relay", "wall", "cloud", "planet", "star", "galaxy", "void"},
    {"milky", "andromeda", "magellanic", "triangulum"},
]


def _norm_tokens(text: str) -> List[str]:
    t = text.lower().replace("-", " ").replace("m³", " m3 ").replace("°", " deg ")
    t = re.sub(r"cubic\s+(meter|metre|metres|meters)", "m3", t)
    t = re.sub(r"per\s+m\^?3", "m3", t)
    toks = re.findall(r"[a-z]+|\d+(?:\.\d+)?", t)
    out: List[str] = []
    for w in toks:
        w = SYNONYM.get(w, w)
        if w in NUM_WORDS and NUM_WORDS[w] is not None:
            w = NUM_WORDS[w]
        if w in STOP or w in HEDGE or w == "cubic" or w == "meter" and "cubic_meter" in out:
            continue
        if w.endswith("s") and len(w) > 4 and not w.endswith("ss") and not re.match(r"\d", w):
            w = SYNONYM.get(w[:-1], w[:-1])
        out.append(SYNONYM.get(w, w))
    return out


class RuleBasedNLI:
    def __init__(self, coverage: float = 0.8):
        self.coverage = coverage

    def entails(self, premise: str, hypothesis: str) -> bool:
        p, h = _norm_tokens(premise), _norm_tokens(hypothesis)
        if not h:
            return False
        ps, hs = set(p), set(h)
        nums_p = {x for x in ps if re.match(r"\d", x)}
        nums_h = {x for x in hs if re.match(r"\d", x)}
        if not nums_h <= nums_p:
            return False
        if bool(ps & NEGATION) != bool(hs & NEGATION):
            return False
        for g in EXCLUSIVE_GROUPS:
            if (ps & g) and (hs & g) and not (ps & g) & (hs & g):
                return False
        return len(hs & ps) / len(hs) >= self.coverage

    def equivalent(self, a: str, b: str) -> bool:
        return self.entails(a, b) and self.entails(b, a)


@dataclass
class SampledGeneration:
    text: str
    token_logprobs: List[float] = field(default_factory=list)

    @property
    def n_tokens(self) -> int:
        return len(self.token_logprobs)

    @property
    def mean_logprob(self) -> float:
        return sum(self.token_logprobs) / len(self.token_logprobs) if self.token_logprobs else -1.0

    @property
    def perplexity(self) -> float:
        return math.exp(-self.mean_logprob)


def entropy_bits(probs: Sequence[float]) -> float:
    return round(-sum(p * math.log2(p) for p in probs if p > 0), 6) + 0.0


@dataclass
class SEResult:
    k: int
    clusters: List[List[int]]
    p_discrete: List[float]
    p_weighted: List[float]
    se_discrete: float
    se_weighted: float
    h_lex: float
    mean_perplexity: float
    decision: str
    answer: Optional[str]
    tau: float


class SemanticEntropyEstimator:
    def __init__(self, nli=None, tau_se: float = TAU_SE, use: str = "discrete"):
        assert use in ("discrete", "weighted")
        self.nli = nli or RuleBasedNLI()
        self.tau, self.use = tau_se, use

    def cluster(self, gens: Sequence[SampledGeneration]) -> List[List[int]]:
        clusters: List[List[int]] = []
        for i, g in enumerate(gens):
            for c in clusters:
                rep = gens[c[0]].text
                if self.nli.entails(rep, g.text) and self.nli.entails(g.text, rep):      # bidirectional
                    c.append(i)
                    break
            else:
                clusters.append([i])
        return clusters

    @staticmethod
    def lexical_entropy(gens: Sequence[SampledGeneration]) -> float:
        counts = Counter(re.sub(r"\s+", " ", g.text.strip().lower()) for g in gens)
        n = len(gens)
        return entropy_bits([c / n for c in counts.values()])

    def estimate(self, gens: Sequence[SampledGeneration]) -> SEResult:
        if not gens:
            raise ValueError("need at least one generation")
        k = len(gens)
        cl = self.cluster(gens)
        pd = [len(c) / k for c in cl]
        w = [math.exp(g.mean_logprob) for g in gens]                     # length-normalised sequence likelihood
        tot = sum(w)
        pw = [sum(w[i] for i in c) / tot for c in cl]
        se_d, se_w = entropy_bits(pd), entropy_bits(pw)
        se = se_d if self.use == "discrete" else se_w
        abstain = se > self.tau
        best = max(range(len(cl)), key=lambda j: (pw[j], pd[j]))
        rep = max(cl[best], key=lambda i: gens[i].mean_logprob)
        return SEResult(k, cl, [round(x, 4) for x in pd], [round(x, 4) for x in pw], se_d, se_w, self.lexical_entropy(gens),
                        round(sum(g.perplexity for g in gens) / k, 3), ABSTAIN if abstain else ANSWER, None if abstain else gens[rep].text, self.tau)


def calibrate_tau(ses: Sequence[float], correct: Sequence[bool], grid: Optional[Sequence[float]] = None) -> Dict[str, float]:
    """Pick the tau (answer when SE <= tau) with the best accuracy over answered-correct + abstained-wrong. Ties -> smaller tau."""
    grid = list(grid) if grid else sorted(set([0.0] + [round(x, 4) for x in ses]))
    best = None
    for t in grid:
        good = sum((s <= t) == c for s, c in zip(ses, correct))
        acc = good / len(ses)
        if best is None or acc > best[1] + 1e-12:
            best = (t, acc)
    t = best[0]
    answered = [c for s, c in zip(ses, correct) if s <= t]
    return dict(tau=t, accuracy=round(best[1], 4), answered=len(answered), abstained=len(ses) - len(answered),
                accuracy_on_answered=round(sum(answered) / len(answered), 4) if answered else float("nan"))


# ============================================================================ demo scenarios
def _gen(text: str, lp: float = -0.25) -> SampledGeneration:
    return SampledGeneration(text, [lp] * max(1, len(text.split())))


PARAPHRASE_TRAP = [_gen(t) for t in (
    "The buoy measures about 1 hydrogen atom per cubic meter.",
    "Roughly one atom of hydrogen per cubic meter is what the buoy measures.",
    "A density near 1 H atom per m3 is measured by the buoy.",
    "The measured density at the buoy is approximately one hydrogen atom in each cubic metre.")]
VOID_MIRAGE = [_gen(t, lp) for t, lp in (
    ("A dormant filament of dark matter lies at the centre of the void.", -0.22),
    ("At the centre sits a dark-matter filament, dormant.", -0.24),
    ("A rogue black hole lies at the centre of the void.", -0.21),
    ("An abandoned alien relay station lies at the centre of the void.", -0.26))]
MOSTLY_CONSISTENT = [_gen(t) for t in (
    "The buoy is 3 million light years from Andromeda.", "The buoy lies 3 million light years away from Andromeda.",
    "Andromeda is 3 million light years from the buoy.", "The buoy is 9 million light years from Andromeda.")]
FULL_CONFAB = [_gen(t) for t in (
    "The signal came from a helium cloud.", "The signal came from an iron planet.", "The signal came from a neon star.", "The signal came from a carbon galaxy.")]
SCENARIOS = [("Paraphrase Trap", PARAPHRASE_TRAP, True), ("Void Mirage", VOID_MIRAGE, False), ("Mostly consistent (3+1)", MOSTLY_CONSISTENT, True), ("Full confabulation", FULL_CONFAB, False)]


def main() -> None:
    est = SemanticEntropyEstimator()
    print("SEC-10-VOID  Station 1  Semantic Entropy hallucination quantifier\n")
    print(f"{'scenario':<26}{'clusters':<14}{'H_lex':>7}{'SE_disc':>9}{'SE_wt':>8}{'mean ppl':>10}  decision")
    ses, ok = [], []
    for name, gens, good in SCENARIOS:
        r = est.estimate(gens)
        print(f"{name:<26}{str([len(c) for c in r.clusters]):<14}{r.h_lex:>7.2f}{r.se_discrete:>9.3f}{r.se_weighted:>8.3f}{r.mean_perplexity:>10.2f}  {r.decision}")
        ses.append(r.se_discrete); ok.append(good)
    r = est.estimate(PARAPHRASE_TRAP)
    print("\nParaphrase Trap: 4 different strings (H_lex = %.2f bits) but one meaning (SE = %.2f bits) -> %s: %s" % (r.h_lex, r.se_discrete, r.decision, r.answer))
    r = est.estimate(VOID_MIRAGE)
    print("Void Mirage    : perplexity %.2f looks calm, yet SE = %.2f bits > tau %.1f -> %s" % (r.mean_perplexity, r.se_discrete, r.tau, r.decision))
    print("\nCalibration on these 4 synthetic cases (toy):", calibrate_tau(ses, ok))


if __name__ == "__main__":
    main()
