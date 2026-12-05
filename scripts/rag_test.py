"""Grade retrieval on the 100 cases in tests/rag_cases.py.

  uv run scripts/rag_test.py              # current retrieval
  uv run scripts/rag_test.py --baseline   # the old retrieval, for comparison
  uv run scripts/rag_test.py --holdout    # 40 unseen cases
  uv run scripts/rag_test.py -v           # print every case
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kb import KnowledgeBase  # noqa: E402
from tests.rag_cases import CASES as MAIN_CASES  # noqa: E402
from tests.rag_holdout import CASES as HOLDOUT_CASES  # noqa: E402

FAQ_PREFIX = {
    "FREEDOM": "FREEDOM", "MONEYBACK_PLUS": "MONEYBACK+", "MILLENNIA": "MILLENNIA",
    "PIXEL_GO": "PIXEL GO", "PIXEL_PLAY": "PIXEL PLAY", "UPI_RUPAY": "HDFC UPI RUPAY",
    "DINERS_PRIVILEGE": "DINERS CLUB PRIVILEGE", "REGALIA_GOLD": "REGALIA GOLD",
    "DINERS_BLACK_METAL": "DINERS CLUB BLACK METAL", "INFINIA_METAL": "INFINIA METAL",
}


def truth_cards(kb: KnowledgeBase, chunk: dict) -> set[str]:
    """Ground truth (independent of the retriever): which card(s) a chunk states facts about."""
    kind, name = chunk["id"].split(":", 1)
    if kind in ("PRODUCT", "RULES"):
        return set() if name in ("COMMON SOC", "SEGMENTS AND FILTERS") else {name}
    prefix = name.rsplit("-", 1)[0]
    if prefix in FAQ_PREFIX:
        return {FAQ_PREFIX[prefix]}
    return set(kb.named_cards(chunk["text"]))  # general FAQ that quotes specific cards


def baseline(kb, prior, agent_text, user):
    res = kb.search(user, k=3, boost_text=f"{agent_text}\n{user}")
    rules = kb.best_rules(user)
    if rules["id"] not in {r["id"] for r in res}:
        res.append(rules)
    return res


def current(kb, prior, agent_text, user):
    focus = kb.update_focus(prior, agent_text, user)
    return kb.retrieve(user, focus=focus, needs_text=user)


def main() -> None:
    kb = KnowledgeBase()
    CASES = HOLDOUT_CASES if "--holdout" in sys.argv else MAIN_CASES
    fn = baseline if "--baseline" in sys.argv else current
    verbose = "-v" in sys.argv
    fails, by_group = [], {}
    for cid, prior, agent_text, user, must, only, rules in CASES:
        got = fn(kb, prior, agent_text, user)
        ids = [c["id"] for c in got]
        problems = []
        missing = [m for m in must if m not in ids]
        if missing:
            problems.append(f"missing {missing}")
        if only is not None:
            leaks = [c["id"] for c in got if truth_cards(kb, c) - set(only)]
            if leaks:
                problems.append(f"other-card chunks {leaks}")
        if rules is not None:
            got_rules = [i for i in ids if i.startswith("RULES:")]
            if not got_rules or got_rules[0] not in rules:
                problems.append(f"rules {got_rules or 'none'} not in {sorted(rules)}")
        g = cid[0]
        by_group.setdefault(g, [0, 0])
        by_group[g][1] += 1
        if problems:
            fails.append((cid, user, ids, problems))
        else:
            by_group[g][0] += 1
        if verbose:
            print(f"{'PASS' if not problems else 'FAIL'} {cid} {user[:60]!r} -> {ids}")
    names = {"H": "Held-out (unseen)", "A": "Named card facts", "B": "Follow-ups (no card name)", "C": "Comparisons",
             "D": "Switching cards", "E": "Discovery (needs → rules)", "F": "General FAQs", "G": "Hindi / Hinglish"}
    print(f"\n{'BASELINE' if fn is baseline else 'CURRENT'} retrieval")
    for g, (ok, n) in by_group.items():
        print(f"  {names[g]:28} {ok:3}/{n}")
    print(f"  {'TOTAL':28} {len(CASES) - len(fails):3}/{len(CASES)}")
    if fails:
        print("\nFailures:")
        for cid, user, ids, problems in fails:
            print(f"  {cid} {user[:55]!r}\n       got {ids}\n       {'; '.join(problems)}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
