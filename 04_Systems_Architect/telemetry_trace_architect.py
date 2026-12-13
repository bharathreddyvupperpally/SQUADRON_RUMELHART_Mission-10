"""telemetry_trace_architect.py - Station 4 (Systems Architect), SEC-10-VOID
OpenTelemetry-GenAI-style distributed tracing for AURA's agent trajectory.

AgentSpan           one unit of work: AGENT, LLM, RETRIEVER, TOOL or GUARDRAIL, with gen_ai.* attributes.
AgentTraceCollector builds the span DAG and enforces: exactly one root, every parent exists, no cycles, valid kinds,
                    child interval inside parent interval. It rolls up tokens and USD cost, computes a critical-path
                    latency breakdown (sums exactly to the root duration) and escalates statuses:
                      semantic entropy above tau_SE        -> WARNING_HIGH_ENTROPY
                      security verdict BLOCK / canary hit  -> BLOCKED_SECURITY
                    Escalation propagates to every ancestor (status only ever rises: OK < WARNING < BLOCKED).
Time is passed in explicitly (milliseconds), so traces are deterministic and testable.
Limits: this is a local, in-memory model of the OTel GenAI semantic conventions (attribute names follow gen_ai.*),
not an OTLP exporter; prices are assumed placeholders. Standard library only.   Run: python telemetry_trace_architect.py
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

KINDS = ("AGENT", "LLM", "RETRIEVER", "TOOL", "GUARDRAIL")
OK, WARN, BLOCKED, ERROR = "OK", "WARNING_HIGH_ENTROPY", "BLOCKED_SECURITY", "ERROR"
RANK = {OK: 0, WARN: 1, BLOCKED: 2}
TAU_SE_DEFAULT = 1.0
# ASSUMED placeholder prices, USD per 1M tokens (input, output). Replace with your provider's real prices.
PRICES = {"aura-large": (3.00, 15.00), "aura-small": (0.25, 1.25), "aura-quarantine": (0.25, 1.25), "default": (1.00, 4.00)}


class TraceError(ValueError):
    pass


@dataclass
class AgentSpan:
    span_id: str
    name: str
    kind: str
    start_ms: float
    end_ms: float
    parent_id: Optional[str] = None
    attributes: Dict[str, object] = field(default_factory=dict)
    status: str = OK
    events: List[Tuple[float, str]] = field(default_factory=list)

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms

    @property
    def input_tokens(self) -> int:
        return int(self.attributes.get("gen_ai.usage.input_tokens", 0))

    @property
    def output_tokens(self) -> int:
        return int(self.attributes.get("gen_ai.usage.output_tokens", 0))

    def cost_usd(self) -> float:
        if self.kind != "LLM":
            return 0.0
        pin, pout = PRICES.get(str(self.attributes.get("gen_ai.request.model", "default")), PRICES["default"])
        return (self.input_tokens * pin + self.output_tokens * pout) / 1e6


class AgentTraceCollector:
    def __init__(self, trace_name: str = "aura.mission", tau_se: float = TAU_SE_DEFAULT):
        self.trace_name, self.tau_se = trace_name, tau_se
        self.spans: Dict[str, AgentSpan] = {}
        self.order: List[str] = []

    # ------------------------------------------------------------------ build
    def add(self, span: AgentSpan) -> AgentSpan:
        if span.span_id in self.spans:
            raise TraceError(f"duplicate span_id {span.span_id}")
        if span.kind not in KINDS:
            raise TraceError(f"invalid span kind {span.kind!r}")
        if span.end_ms < span.start_ms:
            raise TraceError(f"{span.span_id}: end before start")
        self.spans[span.span_id] = span
        self.order.append(span.span_id)
        self.escalate(span)
        return span

    def span(self, span_id: str, name: str, kind: str, start_ms: float, end_ms: float, parent: Optional[str] = None, **attrs) -> AgentSpan:
        return self.add(AgentSpan(span_id, name, kind, start_ms, end_ms, parent, dict(attrs)))

    def children(self, span_id: str) -> List[AgentSpan]:
        return [s for s in self.spans.values() if s.parent_id == span_id]

    def root(self) -> AgentSpan:
        roots = [s for s in self.spans.values() if s.parent_id is None]
        if len(roots) != 1:
            raise TraceError(f"expected exactly one root span, found {len(roots)}")
        return roots[0]

    # ------------------------------------------------------------------ validate
    def validate(self) -> List[str]:
        """Return a list of problems (empty = valid DAG). Raises nothing, so callers can report all issues at once."""
        problems: List[str] = []
        roots = [s for s in self.spans.values() if s.parent_id is None]
        if len(roots) != 1:
            problems.append(f"roots: expected 1, found {len(roots)}")
        elif roots[0].kind != "AGENT":
            problems.append("root span must be kind AGENT")
        for s in self.spans.values():
            if s.parent_id is not None and s.parent_id not in self.spans:
                problems.append(f"{s.span_id}: unknown parent {s.parent_id}")
            elif s.parent_id is not None:
                p = self.spans[s.parent_id]
                if s.start_ms < p.start_ms - 1e-9 or s.end_ms > p.end_ms + 1e-9:
                    problems.append(f"{s.span_id}: interval [{s.start_ms},{s.end_ms}] outside parent {p.span_id} [{p.start_ms},{p.end_ms}]")
        for sid in self.spans:                               # cycle check by walking parent links
            seen, cur = set(), sid
            while cur is not None and cur in self.spans:
                if cur in seen:
                    problems.append(f"cycle through {sid}")
                    break
                seen.add(cur)
                cur = self.spans[cur].parent_id
        reach = set()
        if len(roots) == 1:
            stack = [roots[0].span_id]
            while stack:
                x = stack.pop()
                reach.add(x)
                stack += [c.span_id for c in self.children(x)]
            for sid in self.spans:
                if sid not in reach and not any("cycle" in p and sid in p for p in problems):
                    problems.append(f"{sid}: not reachable from the root")
        return problems

    # ------------------------------------------------------------------ escalation
    def escalate(self, span: AgentSpan) -> str:
        """Raise this span's status from its safety attributes, then propagate to ancestors."""
        a = span.attributes
        new = span.status
        se = a.get("aura.semantic_entropy_bits")
        if se is not None and float(se) > self.tau_se:
            new = max(new, WARN, key=lambda s: RANK.get(s, 0))
            span.events.append((span.end_ms, f"semantic entropy {float(se):.2f} bits > tau_SE {self.tau_se}"))
        if str(a.get("aura.security.verdict", "")).upper() == "BLOCK" or a.get("aura.canary.tripped") is True:
            new = max(new, BLOCKED, key=lambda s: RANK.get(s, 0))
            span.events.append((span.end_ms, "security verdict BLOCK / canary tripped"))
        span.status = new
        if new in (WARN, BLOCKED):
            cur = span.parent_id
            while cur is not None and cur in self.spans:
                p = self.spans[cur]
                if RANK.get(p.status, 0) < RANK[new]:
                    p.status = new
                    p.events.append((span.end_ms, f"escalated from {span.span_id}"))
                cur = p.parent_id
        return new

    def escalate_late(self, span_id: str, **attrs) -> str:
        """Attach attributes learned after the span was recorded (e.g. a late guardrail score) and re-evaluate."""
        s = self.spans[span_id]
        s.attributes.update(attrs)
        return self.escalate(s)

    # ------------------------------------------------------------------ rollups
    def rollup(self) -> Dict[str, object]:
        by_kind: Dict[str, Dict[str, float]] = {k: dict(spans=0, input_tokens=0, output_tokens=0, cost_usd=0.0) for k in KINDS}
        for s in self.spans.values():
            r = by_kind[s.kind]
            r["spans"] += 1
            r["input_tokens"] += s.input_tokens
            r["output_tokens"] += s.output_tokens
            r["cost_usd"] += s.cost_usd()
        total = dict(input_tokens=sum(r["input_tokens"] for r in by_kind.values()), output_tokens=sum(r["output_tokens"] for r in by_kind.values()),
                     cost_usd=round(sum(r["cost_usd"] for r in by_kind.values()), 6))
        worst = max((s.status for s in self.spans.values()), key=lambda x: RANK.get(x, 0), default=OK)
        return dict(by_kind=by_kind, total=total, worst_status=worst, n_spans=len(self.spans))

    def critical_path(self) -> Dict[str, object]:
        """Walk back from the root's end: at each point the child that finishes last (and not after `cursor`) is on the
        critical path; time not covered by any child is the parent's own time. Segments sum exactly to the root duration."""
        root = self.root()
        segs: List[Tuple[str, str, float]] = []           # (span_id, kind, ms)

        def walk(s: AgentSpan, lo: float, hi: float) -> None:
            cursor = hi
            kids = sorted(self.children(s.span_id), key=lambda c: -c.end_ms)
            for c in kids:
                if c.end_ms > cursor + 1e-9 or c.end_ms <= c.start_ms:
                    continue                      # overlaps a later critical child (parallel work) or is empty
                gap = cursor - c.end_ms
                if gap > 1e-9:
                    segs.append((s.span_id, s.kind, gap))
                walk(c, max(c.start_ms, lo), c.end_ms)
                cursor = max(c.start_ms, lo)
            if cursor - lo > 1e-9:
                segs.append((s.span_id, s.kind, cursor - lo))

        walk(root, root.start_ms, root.end_ms)
        by_kind: Dict[str, float] = {}
        by_span: Dict[str, float] = {}
        for sid, k, ms in segs:
            by_kind[k] = by_kind.get(k, 0.0) + ms
            by_span[sid] = by_span.get(sid, 0.0) + ms
        return dict(total_ms=round(sum(ms for _, _, ms in segs), 6), root_ms=root.duration_ms,
                    by_kind={k: round(v, 3) for k, v in by_kind.items()}, by_span={k: round(v, 3) for k, v in by_span.items()})

    # ------------------------------------------------------------------ export
    def to_otel(self) -> Dict[str, object]:
        """OTLP/JSON-shaped dict (resourceSpans -> scopeSpans -> spans). trace_id is a stable hash of name + span ids."""
        trace_id = hashlib.sha256((self.trace_name + "|" + "|".join(self.order)).encode()).hexdigest()[:32]
        spans = []
        for sid in self.order:
            s = self.spans[sid]
            spans.append(dict(traceId=trace_id, spanId=hashlib.sha256(sid.encode()).hexdigest()[:16],
                              parentSpanId=hashlib.sha256(s.parent_id.encode()).hexdigest()[:16] if s.parent_id else "",
                              name=s.name, kind="SPAN_KIND_INTERNAL", startTimeUnixNano=int(s.start_ms * 1e6), endTimeUnixNano=int(s.end_ms * 1e6),
                              attributes=[dict(key="aura.span.kind", value=s.kind), dict(key="aura.status", value=s.status)] + [dict(key=k, value=v) for k, v in s.attributes.items()],
                              events=[dict(timeUnixNano=int(t * 1e6), name=n) for t, n in s.events]))
        return dict(resourceSpans=[dict(resource=dict(attributes=[dict(key="service.name", value="aura-subsystem-10")]),
                                        scopeSpans=[dict(scope=dict(name="aura.genai"), spans=spans)])])

    def tree(self) -> str:
        lines: List[str] = []

        def rec(s: AgentSpan, d: int) -> None:
            tok = f" tok {s.input_tokens}/{s.output_tokens}" if s.kind == "LLM" else ""
            lines.append(f"{'  ' * d}{s.kind:<9} {s.name:<28} {s.duration_ms:>7.1f} ms{tok}  [{s.status}]")
            for c in sorted(self.children(s.span_id), key=lambda c: c.start_ms):
                rec(c, d + 1)
        rec(self.root(), 0)
        return "\n".join(lines)


# ============================================================================== demo
def demo_trace(high_entropy: bool = False, attack: bool = False) -> AgentTraceCollector:
    c = AgentTraceCollector("aura.void.mission")
    c.span("a", "agent.void_navigation", "AGENT", 0, 1000)
    c.span("r1", "retrieve.buoy_telemetry", "RETRIEVER", 10, 90, "a", **{"db.system": "hbm-index", "aura.docs": 4})
    c.span("g1", "guardrail.spotlight", "GUARDRAIL", 90, 110, "a", **{"aura.security.verdict": "BLOCK" if attack else "ALLOW", "aura.canary.tripped": False})
    c.span("l1", "llm.quarantined_extract", "LLM", 110, 250, "a", **{"gen_ai.request.model": "aura-quarantine", "gen_ai.usage.input_tokens": 600, "gen_ai.usage.output_tokens": 40})
    c.span("l2", "llm.privileged_plan", "LLM", 250, 700, "a", **{"gen_ai.request.model": "aura-large", "gen_ai.usage.input_tokens": 1200, "gen_ai.usage.output_tokens": 220})
    c.span("t1", "tool.read_telemetry", "TOOL", 300, 400, "l2")
    c.span("t2", "tool.adjust_heading", "TOOL", 450, 650, "l2", **{"aura.tool.params": "delta_deg=2.5"})
    c.span("g2", "guardrail.semantic_entropy", "GUARDRAIL", 700, 780, "a", **{"aura.semantic_entropy_bits": 1.5 if high_entropy else 0.0})
    c.span("l3", "llm.final_answer", "LLM", 780, 980, "a", **{"gen_ai.request.model": "aura-large", "gen_ai.usage.input_tokens": 900, "gen_ai.usage.output_tokens": 150})
    return c


def main() -> None:
    print("SEC-10-VOID  Station 4  OpenTelemetry GenAI distributed tracer\n")
    for label, kw in (("clean trajectory", {}), ("high-entropy answer", dict(high_entropy=True)), ("injection blocked by guardrail", dict(attack=True))):
        c = demo_trace(**kw)
        print(f"--- {label}: validation problems: {c.validate() or 'none'}")
        print(c.tree())
        r = c.rollup()
        print(f"    tokens in/out {r['total']['input_tokens']}/{r['total']['output_tokens']}  cost ${r['total']['cost_usd']:.6f}  worst status {r['worst_status']}")
    cp = demo_trace().critical_path()
    print("\nCritical path (ms by kind):", cp["by_kind"], "| sum", cp["total_ms"], "= root", cp["root_ms"])
    bad = AgentTraceCollector()
    bad.span("x", "root1", "AGENT", 0, 10)
    bad.span("y", "root2", "AGENT", 0, 10)
    print("Two roots ->", bad.validate())


if __name__ == "__main__":
    main()
