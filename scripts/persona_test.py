"""Run the 40 hand-written personas in tests/reco_personas.py through the engine.

  uv run scripts/persona_test.py      # -v to print every conversation
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import recommender as R  # noqa: E402
from tests.reco_personas import NEUTRAL, PERSONAS  # noqa: E402


def main() -> None:
    passed = 0
    for pid, story, answers, expected, must_ask in PERSONAS:
        truth = {**NEUTRAL, **answers}
        p = R.Profile(debt_stress=truth.get("debt_stress"))
        asked = []
        for _ in range(20):
            step = R.next_step(p)
            if step["action"] != "ask":
                break
            asked.append(step["slot"])
            p.update(**{step["slot"]: truth[step["slot"]]})
        got = step.get("card") or step["action"]
        problems = []
        if got not in expected:
            problems.append(f"got {got}, expected {sorted(expected)}")
        missing = [q for q in must_ask if q not in asked]
        if missing:
            problems.append(f"did not ask {missing}")
        passed += not problems
        if problems or "-v" in sys.argv:
            print(f"{'PASS' if not problems else 'FAIL'} {pid} {story}\n     asked {asked} -> {got}"
                  + (f" (trade-off: {step['trade_off']})" if step.get("trade_off") else "")
                  + ("" if not problems else "\n     " + "; ".join(problems)))
    print(f"\n{passed}/{len(PERSONAS)} personas got the expected card after the right questions")
    sys.exit(0 if passed == len(PERSONAS) else 1)


if __name__ == "__main__":
    main()
