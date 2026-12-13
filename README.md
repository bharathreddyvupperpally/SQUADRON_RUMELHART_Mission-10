# AURA squad submission 10 — Mission 10: Intergalactic Void (SEC-10-VOID)

**Observability, injection defence and calibrated uncertainty:** an OpenTelemetry-GenAI-style span-DAG tracer with cost, critical-path and
safety escalation; spotlighting + datamarking, HMAC canary tokens and a Dual-LLM variable contract against indirect prompt injection;
Semantic Entropy with bidirectional NLI clustering and abstention; and a multi-turn threat detector with a least-privilege
(RBAC + parameter bounds + human-in-the-loop) tool firewall against the Ship Anomaly 10 Red-Team assault.

Course: Conversational AI — Winter Semester 2026/27 · Squad RUMELHART · USSE Noosphere Bridge Crew

Pure Python (standard library only, 3.9+). No installs, no network, no API keys. Every run is deterministic.

| Folder | Station | Main files |
|---|---|---|
| `01_Data_Specialist` | Semantic Entropy | `semantic_entropy_estimator.py`, `test_semantic_entropy_estimator.py` |
| `02_Protocol_Specialist` | Spotlighting, canaries, Dual-LLM | `dual_defense_injection_protocol.py`, `test_dual_defense_injection_protocol.py` |
| `03_Security_Sentinel` | Threat detector, tool firewall | `redteam_privilege_sentinel.py`, `test_redteam_privilege_sentinel.py` |
| `04_Systems_Architect` | Tracer and integration | `telemetry_trace_architect.py`, `run_mission.py`, `test_telemetry_trace_architect.py`, `test_integration.py`, `architecture_diagram.dot/.png`, `mission_results.json` |
| root | Full squad | `ps10_solution.ipynb`, `README.md`, `requirements.txt`, `COMMANDS FOR MISSION-10.txt`, `AURA_File_Guide_M10.xlsx`, final report (`.docx`, `.pdf`) |

Keep the four station folders side by side: `run_mission.py`, `test_integration.py` and the notebook import from all of them.

```bash
(cd 04_Systems_Architect   && python telemetry_trace_architect.py)
(cd 02_Protocol_Specialist && python dual_defense_injection_protocol.py)
(cd 01_Data_Specialist     && python semantic_entropy_estimator.py)
(cd 03_Security_Sentinel   && python redteam_privilege_sentinel.py)
(cd 04_Systems_Architect   && python run_mission.py)
```

106 tests in five files (see `COMMANDS FOR MISSION-10.txt`). Moodle: upload the report PDF as `mission-10-doc.pdf`.

## Honest limits
The language model, NLI judge, extractor, threat lexicons and the attacked "agent" are deterministic hand-written stand-ins; attack-success
numbers describe that simulated victim only. Spotlighting's effect on a real model was not measured. Tracer prices are placeholders.
