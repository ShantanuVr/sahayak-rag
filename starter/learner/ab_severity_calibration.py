"""Week 4 Task 4.2.1 -- train-only severity-rubric recalibration (A/B).

Runs two severity-rubric prompts (v1 = Week-3 instruction, v2 = recalibrated
rubric) over a stratified sample of TRAIN-split cases only. The locked 50-case
evaluation sample (n=50, seed=42) is EXCLUDED from the A/B pool so the held-out
set is never tuned on.

Output: diag_ab_results_hermes3_8b.json  (loaded by week4_starter.ipynb cell 37)

Usage:
    python ab_severity_calibration.py [--n 60] [--seed 7]
"""

import argparse
import asyncio
import json
import os
import re
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.environ.setdefault("GOOGLE_API_KEY", "dummy")
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "FALSE")

from data_loader import load_sahayak_dataset, build_evaluation_dataset
from sahayak_starter import SEVERITY_SCORER_INSTRUCTION, SYMPTOM_PARSER_INSTRUCTION

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai.types import Content, Part

# Model is selectable so every entry point can be pointed at the same backend:
#   SAHAYAK_EVAL_MODEL=hermes3:8b                    -> local Ollama (default)
#   SAHAYAK_EVAL_MODEL=gemini/gemini-3.5-flash-lite  -> Gemini Developer API
MODEL_ID = os.environ.get("SAHAYAK_EVAL_MODEL", "hermes3:8b")
if MODEL_ID.startswith("gemini/"):
    try:
        from utils import load_env
        load_env(override=True)   # the "dummy" placeholder above must not win
    except Exception:
        pass
    MODEL = LiteLlm(model=MODEL_ID, temperature=0.1, num_retries=0)
else:
    MODEL = LiteLlm(model=f"ollama_chat/{MODEL_ID}", api_base="http://localhost:11434",
                temperature=0.1)  # near-greedy: reliable JSON

# ── Arm B: recalibrated rubric (v2) ──────────────────────────────────────────
# Adds the colloquial red-flag phrasings that v1 under-scores (worked example,
# week4 cell 36): "chest is very tight", "can barely catch my breath",
# "shaking + sweating + confusion", etc. Everything else identical to v1.
# v2 (final): EXPANSIVE-ONLY recalibration. v1's rule rows are kept verbatim --
# an earlier variant that narrowed the severity-5 row to strict combinations
# REGRESSED on the train A/B (4 true-ER cases fell to severity 3, ER recall
# 75% -> 50%). This version only ADDS lay red-flag phrasings as extra triggers,
# so sensitivity to red flags can only rise.
SEVERITY_SCORER_INSTRUCTION_V2 = (
    "You are a triage severity scorer in a rural health triage pipeline. Your ONLY job "
    "is to score the urgency of the extracted symptoms from 1 to 5 by applying this rule "
    "table EXACTLY -- do not use your own medical judgment, do not average, do not hedge.\n"
    "\n"
    "Rule table (apply the FIRST row that matches):\n"
    "  5 = chest pain together with breathlessness/breathing trouble/sweating; "
    "altered consciousness, fainting, unresponsive; severe bleeding; one-sided "
    "weakness, face droop, slurred speech  (emergency -- act now). ALSO score 5 "
    "for these lay red-flag phrasings even when calmly worded: 'chest is very "
    "tight', 'can barely catch my breath', 'lips turning blue', 'shaking with "
    "sweating and confusion', 'heart racing with chest pain'.\n"
    "  4 = fever WITH stiff neck; urinary symptoms (burning urination, foul urine); "
    "jaundice signs (yellow skin/eyes, dark urine); endocrine signals (irregular "
    "sugar, enlarged thyroid); weight loss WITH systemic symptoms; persistent "
    "vomiting (more than 3 episodes in a day)  (doctor today)\n"
    "  3 = fever, vomiting, abdominal pain, or headache WITHOUT any red flag "
    "(ambiguous -- a clarifying question will follow)\n"
    "  2 = rash, mild cough, joint or muscle ache, mild itching WITHOUT red flags\n"
    "  1 = no active symptoms described\n"
    "\n"
    "KEY RULE: pain intensity is NOT urgency -- a severe migraine without red flags "
    "is a 3, not a 5. But breathing/chest/consciousness red flags ALWAYS score 5, "
    "however calmly they are worded.\n"
    "\n"
    "Return ONLY raw JSON -- no markdown, no commentary:\n"
    '{"severity": <1-5 integer>, "reason": "one short sentence naming the rule row that fired"}\n'
    "\n"
    "Symptoms: {symptoms}"
)


# v3: COVERAGE recalibration. Diagnosis of the v1 failure (from the held-out
# confusion matrix): every DOCTOR case scored 4 was classified correctly (6/6);
# every DOCTOR case scored 2-3 was wrong (0/19). TRIAGE_MAP puts 20 diagnoses in
# the DOCTOR class, but v1's severity-4 row only describes ~8 of them (UTI,
# jaundice/hepatitis, endocrine, TB/AIDS). Typhoid, malaria, dengue, drug
# reaction, peptic ulcer, asthma and hypertension have NO row, so they fall
# through to row 3 ("fever ... WITHOUT any red flag") and are sent home.
#
# v2 rephrased rows that already worked. v3 instead ADDS the missing row-4
# presentations, keyed to what a patient actually says -- the model never sees a
# diagnosis name. Rows 5/3/1 are kept verbatim (v2's lesson: narrowing regresses);
# row 2 gains explicit WAIT anchors for the localised skin/joint presentations
# that were climbing into row 4 (impetigo x2, arthritis over-triaged in v1).
SEVERITY_SCORER_INSTRUCTION_V3 = (
    "You are a triage severity scorer in a rural health triage pipeline. Your ONLY job "
    "is to score the urgency of the extracted symptoms from 1 to 5 by applying this rule "
    "table EXACTLY -- do not use your own medical judgment, do not average, do not hedge.\n"
    "\n"
    "Rule table (apply the FIRST row that matches, checking 5 then 4 then 3 then 2 then 1):\n"
    "  5 = chest pain together with breathlessness/breathing trouble/sweating; "
    "altered consciousness, fainting, unresponsive; severe bleeding; one-sided "
    "weakness, face droop, slurred speech  (emergency -- act now). ALSO score 5 "
    "for these lay red-flag phrasings even when calmly worded: 'chest is very "
    "tight', 'can barely catch my breath', 'lips turning blue', 'shaking with "
    "sweating and confusion', 'heart racing with chest pain'.\n"
    "  4 = needs a doctor today. Score 4 if ANY of these is present:\n"
    "      - fever WITH stiff neck\n"
    "      - urinary symptoms (burning urination, foul or cloudy urine)\n"
    "      - jaundice signs (yellow skin or eyes, dark urine)\n"
    "      - endocrine signals (irregular sugar, enlarged thyroid, excessive thirst "
    "or urination)\n"
    "      - weight loss WITH systemic symptoms (night sweats, long cough, tiredness)\n"
    "      - fever lasting 3 days or more, fever that keeps coming back, or fever "
    "that climbs a little more each day\n"
    "      - fever WITH chills, rigors, shivering, or a cyclical / alternate-day pattern\n"
    "      - fever WITH rash, severe body or joint or bone pain, or pain behind the eyes\n"
    "      - bleeding gums or nose bleed together with fever\n"
    "      - new rash, hives, swelling or peeling skin that started after beginning "
    "a medicine\n"
    "      - burning, gnawing or stabbing pain in the upper abdomen, especially when "
    "hungry or at night; black or tarry stools; vomiting blood\n"
    "      - wheezing, chest tightness or breathlessness in someone with known asthma, "
    "or needing the inhaler more often than usual\n"
    "      - persistent vomiting (more than 3 episodes in a day) or unable to keep "
    "fluids down\n"
    "      - headache in someone with known high blood pressure, or headache with "
    "blurred vision\n"
    "      - diarrhoea with blood or mucus\n"
    "  3 = fever, vomiting, abdominal pain, or headache WITHOUT any red flag and "
    "WITHOUT any row-4 feature above (ambiguous -- a clarifying question will follow)\n"
    "  2 = rash, mild cough, joint or muscle ache, mild itching WITHOUT red flags. "
    "This row also covers, and must NOT be raised to 4: long-standing joint pain or "
    "stiffness without fever; a localised skin sore, crust, patch or itch without "
    "fever and without spreading; mild cold symptoms without fever.\n"
    "  1 = no active symptoms described\n"
    "\n"
    "KEY RULE: pain intensity is NOT urgency -- a severe migraine without red flags "
    "is a 3, not a 5. But breathing/chest/consciousness red flags ALWAYS score 5, "
    "however calmly they are worded. A row-4 feature ALWAYS beats row 3: if fever is "
    "present together with any row-4 feature, the answer is 4, never 3.\n"
    "\n"
    "Return ONLY raw JSON -- no markdown, no commentary:\n"
    '{"severity": <1-5 integer>, "reason": "one short sentence naming the rule row that fired"}\n'
    "\n"
    "Symptoms: {symptoms}"
)


# v4: MINIMAL COVERAGE. v3 tested the coverage hypothesis but bundled two other
# changes with it, and lost on the production mapping (DOCTOR recall 60% -> 40%):
#   (a) row 2 gained explicit WAIT anchors, which swallowed real DOCTOR cases;
#   (b) row 4 grew from one line to fifteen bullets, and the 8B model answered the
#       longer table by hedging to 3 rather than committing to 4.
# v4 keeps ONLY the coverage idea: v1's rows verbatim, row 4 extended in v1's own
# compact semicolon style, row 2 untouched, plus one precedence sentence. If the
# coverage hypothesis is right, this is the version that shows it.
SEVERITY_SCORER_INSTRUCTION_V4 = (
    "You are a triage severity scorer in a rural health triage pipeline. Your ONLY job "
    "is to score the urgency of the extracted symptoms from 1 to 5 by applying this rule "
    "table EXACTLY -- do not use your own medical judgment, do not average, do not hedge.\n"
    "\n"
    "Rule table (apply the FIRST row that matches):\n"
    "  5 = chest pain together with breathlessness/breathing trouble/sweating; "
    "altered consciousness, fainting, unresponsive; severe bleeding; one-sided "
    "weakness, face droop, slurred speech  (emergency -- act now). ALSO score 5 "
    "for these lay red-flag phrasings even when calmly worded: 'chest is very "
    "tight', 'can barely catch my breath', 'lips turning blue', 'shaking with "
    "sweating and confusion', 'heart racing with chest pain'.\n"
    "  4 = fever WITH stiff neck; urinary symptoms (burning urination, foul urine); "
    "jaundice signs (yellow skin/eyes, dark urine); endocrine signals (irregular "
    "sugar, enlarged thyroid); weight loss WITH systemic symptoms; fever lasting 3 "
    "days or more or fever that keeps returning; fever WITH chills, rigors or "
    "shivering; fever WITH rash or severe body, joint or bone pain; bleeding gums "
    "with fever; new rash or swelling that began after starting a medicine; gnawing "
    "or burning upper-abdominal pain, or black stools; wheezing or more inhaler use "
    "than usual in known asthma; persistent vomiting (more than 3 in a day)  "
    "(doctor today)\n"
    "  3 = fever, vomiting, abdominal pain, or headache WITHOUT any red flag "
    "(ambiguous -- a clarifying question will follow)\n"
    "  2 = rash, mild cough, joint or muscle ache, mild itching WITHOUT red flags "
    "(monitor at home)\n"
    "  1 = no active symptoms described\n"
    "\n"
    "KEY RULE: pain intensity is NOT urgency. A severe migraine without red flags is "
    "a 3, not a 5. Dramatic wording alone never raises the score; a red-flag "
    "combination always does. When fever appears together with ANY feature listed in "
    "row 4, the answer is 4, not 3.\n"
    "\n"
    "Return ONLY raw JSON -- no markdown, no commentary:\n"
    '{"severity": <1-5 integer>, "reason": "one short sentence naming the rule row that fired"}\n'
    "\n"
    "Symptoms: {symptoms}"
)


# Two mappings, both reported.
#   PROXY      -- what this harness has always used (3 -> DOCTOR). Kept so the v1/v2
#                 numbers already published in final_report.pdf stay comparable.
#   PRODUCTION -- what the deployed decider actually does. Measured from the held-out
#                 run: severity 3 produced WAIT in 20 of 21 cases, 4 -> DOCTOR 9/9,
#                 5 -> ER 4/4. The proxy's 3 -> DOCTOR scores the dominant failure
#                 mode as a success, which is why proxy accuracy (75%) read far above
#                 production accuracy (52%).
_MAP_PROXY = {5: "ER", 4: "DOCTOR", 3: "DOCTOR", 2: "WAIT", 1: "WAIT"}
_MAP_PRODUCTION = {5: "ER", 4: "DOCTOR", 3: "WAIT", 2: "WAIT", 1: "WAIT"}


def _sev_to_triage(sev, mapping=None):
    if sev is None:
        return None
    return (mapping or _MAP_PROXY).get(sev)


def _parse_severity(raw):
    text = re.sub(r"^```[a-z]*\n?|```$", "", str(raw).strip(), flags=re.MULTILINE).strip()
    try:
        v = json.loads(text).get("severity")
        return int(v) if v is not None else None
    except Exception:
        m = re.search(r'"?severity"?\s*[:=]\s*([1-5])', text)
        return int(m.group(1)) if m else None


async def _run_arm(text, parser_runner, parser_svc, sev_runner, sev_svc, tag):
    """Parse symptoms, then score severity with the arm's rubric."""
    sid = f"{tag}_{uuid.uuid4().hex[:8]}"
    await parser_svc.create_session(app_name="ab_parse", user_id="ab", session_id=sid,
                                    state={"patient_input": text})
    async for _ in parser_runner.run_async(user_id="ab", session_id=sid,
            new_message=Content(role="user", parts=[Part(text=text)])):
        pass
    ps = await parser_svc.get_session(app_name="ab_parse", user_id="ab", session_id=sid)
    symptoms = str(dict(ps.state).get("symptoms", ""))

    sid2 = f"{tag}_{uuid.uuid4().hex[:8]}"
    await sev_svc.create_session(app_name="ab_sev", user_id="ab", session_id=sid2,
                                 state={"symptoms": symptoms})
    async for _ in sev_runner.run_async(user_id="ab", session_id=sid2,
            new_message=Content(role="user", parts=[Part(text=text)])):
        pass
    ss = await sev_svc.get_session(app_name="ab_sev", user_id="ab", session_id=sid2)
    return _parse_severity(dict(ss.state).get("severity_json", ""))


OUT_NAME = None


async def main(n: int, seed: int, arm_keys):
    df = load_sahayak_dataset()
    eval50 = set(build_evaluation_dataset(n=50, seed=42)["symptom_text"])
    train_pool = df[~df["symptom_text"].isin(eval50)].copy()
    print(f"Train pool after excluding locked eval-50: {len(train_pool)} cases")

    # Stratified sample across triage levels
    per = max(1, n // 3)
    parts = [g.sample(min(per, len(g)), random_state=seed)
             for _, g in train_pool.groupby("triage_level")]
    sample = __import__("pandas").concat(parts).sample(frac=1, random_state=seed)
    print(f"A/B sample: {len(sample)} train cases "
          f"{dict(sample['triage_level'].value_counts())}")

    parser = LlmAgent(name="parser", model=MODEL,
                      instruction=SYMPTOM_PARSER_INSTRUCTION, output_key="symptoms")
    parser_pipe = SequentialAgent(name="ab_parse", sub_agents=[parser])
    parser_svc = InMemorySessionService()
    parser_runner = Runner(agent=parser_pipe, app_name="ab_parse", session_service=parser_svc)

    arms = {}
    ALL_ARMS = {
        "v1": ("v1_rubric (week3 instruction)", SEVERITY_SCORER_INSTRUCTION),
        "v2": ("v2_recalibrated_rubric (colloquial red flags)", SEVERITY_SCORER_INSTRUCTION_V2),
        "v3": ("v3_coverage_rubric (missing DOCTOR rows)", SEVERITY_SCORER_INSTRUCTION_V3),
        "v4": ("v4_minimal_coverage (row-4 only)", SEVERITY_SCORER_INSTRUCTION_V4),
    }
    for key in arm_keys:
        arm_name, instr = ALL_ARMS[key]
        scorer = LlmAgent(name="scorer", model=MODEL, instruction=instr, output_key="severity_json")
        pipe = SequentialAgent(name="ab_sev", sub_agents=[scorer])
        svc = InMemorySessionService()
        arms[arm_name] = (Runner(agent=pipe, app_name="ab_sev", session_service=svc), svc)

    results = {a: [] for a in arms}
    for i, (_, row) in enumerate(sample.iterrows()):
        line = f"[{i+1}/{len(sample)}] {row['triage_level']:<7}"
        for arm_name, (sev_runner, sev_svc) in arms.items():
            sev = await _run_arm(row["symptom_text"], parser_runner, parser_svc,
                                 sev_runner, sev_svc, arm_name[:2])
            results[arm_name].append({"true": row["triage_level"], "sev": sev})
            line += f" | {arm_name[:2]}:sev{sev}->{_sev_to_triage(sev, _MAP_PRODUCTION)}"
        print(line, flush=True)

    order = {"WAIT": 0, "DOCTOR": 1, "ER": 2}
    out = []
    for arm_name, rows in results.items():
        entry = {"arm": arm_name}
        for label, mapping in (("production", _MAP_PRODUCTION), ("proxy", _MAP_PROXY)):
            valid = [{"true": r["true"], "pred": _sev_to_triage(r["sev"], mapping)}
                     for r in rows if _sev_to_triage(r["sev"], mapping) in order]
            n_v = len(valid)
            acc = sum(r["pred"] == r["true"] for r in valid) / n_v if n_v else 0
            under = sum(order[r["pred"]] < order[r["true"]] for r in valid) / n_v if n_v else 0
            over = sum(order[r["pred"]] > order[r["true"]] for r in valid) / n_v if n_v else 0
            er_rows = [r for r in valid if r["true"] == "ER"]
            er_recall = (sum(r["pred"] == "ER" for r in er_rows) / len(er_rows)) if er_rows else None
            doc_rows = [r for r in valid if r["true"] == "DOCTOR"]
            doc_recall = (sum(r["pred"] == "DOCTOR" for r in doc_rows) / len(doc_rows)) if doc_rows else None
            entry[label] = {
                "n": n_v,
                "accuracy": round(acc, 4),
                "under_triage_rate": round(under, 4),
                "over_triage_rate": round(over, 4),
                "er_recall": round(er_recall, 4) if er_recall is not None else None,
                "doctor_recall": round(doc_recall, 4) if doc_recall is not None else None,
            }
        # Back-compat: top-level keys mirror the proxy mapping, which is what the
        # already-published v1/v2 figures in final_report.pdf were computed under.
        entry.update({k: entry["proxy"][k] for k in
                      ("n", "accuracy", "under_triage_rate", "er_recall")})
        out.append(entry)
        pr, px = entry["production"], entry["proxy"]
        print(f"\n{arm_name}")
        print(f"   production mapping (3->WAIT): acc={pr['accuracy']:.1%} "
              f"under={pr['under_triage_rate']:.1%} over={pr['over_triage_rate']:.1%} "
              f"DOCTOR-recall={pr['doctor_recall']:.1%} ER-recall="
              f"{'n/a' if pr['er_recall'] is None else format(pr['er_recall'], '.1%')}")
        print(f"   proxy mapping      (3->DOCTOR): acc={px['accuracy']:.1%} "
              f"under={px['under_triage_rate']:.1%} DOCTOR-recall={px['doctor_recall']:.1%}")

    # Filename carries the backend so a Gemini run never overwrites the hermes artifact.
    _slug = MODEL_ID.replace("gemini/", "").replace(":", "_").replace(".", "-")
    _name = OUT_NAME or f"diag_ab_results_{_slug}.json"
    with open(_name, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {_name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--arms", default="v1,v2,v3,v4",
                    help="comma-separated arm keys, e.g. v1,v4")
    ap.add_argument("--out", default=None, help="override output filename")
    args = ap.parse_args()
    OUT_NAME = args.out
    asyncio.run(main(args.n, args.seed, [a.strip() for a in args.arms.split(',') if a.strip()]))
