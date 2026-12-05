"""Stress-test the recommendation engine with thousands of simulated customers.

  uv run scripts/reco_test.py            # 1,120 exhaustive core combos + 5,000 random customers
  uv run scripts/reco_test.py -n 20000   # more random customers
  uv run scripts/reco_test.py --partial  # customers volunteer extra facts mid-answer (partial answers)

Each simulated customer has a full hidden profile. The engine asks questions one by one, the
customer answers truthfully, and the final recommendation is checked against the rulebook:

  R1 never recommends a card the customer is not eligible for (PIXEL for HDFC/ex-PIXEL holders,
     UPI RuPay without an HDFC card, INFINIA without invitation, below published income, ...)
  R2 every prerequisite of the recommended card was asked before recommending
  R3 the need's follow-up questions were asked (everyday -> UPI must?, travel -> where / how often)
  R4 fee limit respected, or the engine says honestly that nothing fits the fee
  R5 UPI is a must -> a UPI-capable card whenever one is available to this customer
  R6 Black Metal only for a premium travel need + premium fee + high spend; never on spend alone
  R7 debt stress -> no recommendation
  R8 no question asked twice, at most 13 questions
  R11 age, employment and income are known before any card that has published eligibility
  R9 the card serves the customer's primary need (or UPI need / honest fallback)
  R10 if no card within the fee limit serves the need, the better-fitting card is offered as a trade-off
  Q  agreement with the best card when EVERYTHING is known (asking less must not change the answer)
"""
import itertools
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import recommender as R  # noqa: E402

SLOTS = [k for k in R.VALUES]


def random_truth(rng: random.Random, **fixed) -> R.Profile:
    t = R.Profile()
    for k in SLOTS:
        setattr(t, k, rng.choice(R.VALUES[k]))
    t.debt_stress = rng.random() < 0.03
    t.infinia_invite = rng.random() < 0.1
    # keep income and spend roughly consistent (people rarely spend more than they earn)
    spend_i = R.SPEND_ORDER.index(t.spend)
    floor = [0, 2, 4, 5, 6][spend_i]  # people rarely spend more than they earn
    t.income = R.INCOME_ORDER[max(floor, R.INCOME_ORDER.index(t.income))]
    t.age = rng.choices(R.VALUES["age"], weights=[4, 55, 30, 6, 5])[0]
    if t.has_hdfc:
        t.prior_pixel = rng.random() < 0.2
    for k, v in fixed.items():
        setattr(t, k, v)
    return t


VOLUNTEER = 0.0  # chance per answer that the customer also volunteers 1-3 other facts (partial answers)


def simulate(truth: R.Profile, rng: random.Random | None = None) -> tuple[list[str], dict, R.Profile]:
    p = R.Profile(debt_stress=truth.debt_stress or None)
    asked = []
    for _ in range(20):
        step = R.next_step(p)
        if step["action"] != "ask":
            return asked, step, p
        asked.append(step["slot"])
        p.update(**{step["slot"]: getattr(truth, step["slot"])})
        if rng and rng.random() < VOLUNTEER:  # "...and I travel abroad sometimes, no HDFC card" style extras
            for k in rng.sample([k for k in SLOTS if k != "debt_stress"], rng.randint(1, 3)):
                p.update(**{k: getattr(truth, k)})
    return asked, {"action": "loop"}, p


def check(truth: R.Profile, rng: random.Random | None = None) -> tuple[list[str], dict, list[str]]:
    asked, step, known = simulate(truth, rng)
    errs = []
    if truth.debt_stress:
        if step["action"] != "stop":
            errs.append("R7 recommended despite debt stress")
        return asked, step, errs
    if step["action"] == "loop":
        return asked, step, ["R8 never finished"]
    if len(asked) != len(set(asked)):
        errs.append(f"R8 repeated question {asked}")
    if len(asked) > R.MAX_QUESTIONS:
        errs.append(f"R8 {len(asked)} questions")
    if step["action"] == "stop":
        open_cards = [c for c in R.CARDS if not R.blocked(c, truth, relax_fee=True)
                      and (c != R.INF or "infinia_invite" in asked)
                      and (c != R.UPI or "upi_must" in asked or truth.need in ("upi", "everyday", "groceries"))]
        if open_cards:
            errs.append(f"stopped although {open_cards} is open")
        return asked, step, errs
    card = step["card"]
    why = R.blocked(card, truth, relax_fee=True)
    if why:
        errs.append(f"R1 {card}: {why}")
    if R.prerequisites(card, known):
        errs.append(f"R2 {card} recommended before asking {R.prerequisites(card, known)}")
    for slot in ["need", "spend", "fee"] + R.FOLLOW_UPS[truth.need]:
        if getattr(known, slot) is None:
            errs.append(f"R3 never learned {slot}")
    if not step["fee_relaxed"] and not R.fee_ok(card, truth):
        errs.append(f"R4 {card} breaks fee {truth.fee}")
    if step["fee_relaxed"] and any(not R.blocked(c, truth) for c in R.CARDS
                                   if c != R.UPI or "upi_must" in asked or truth.need in ("upi", "everyday", "groceries")):
        errs.append("R4 relaxed fee although a card fits it")
    if "upi_must" in asked and truth.upi_must and card not in R.UPI_CAPABLE and any(
            R.serves(c, truth) and not R.blocked(c, truth, relax_fee=step["fee_relaxed"]) for c in R.UPI_CAPABLE):
        errs.append(f"R5 UPI must but got {card}")
    if card == R.DBM and not (truth.need in ("travel", "premium") and truth.premium_ok and truth.fee == "premium"
                              and truth.spend in ("high", "very_high")):
        errs.append("R6 Black Metal without premium need/fee/spend")
    if not R.serves(card, truth) and not step.get("trade_off") and truth.fee != "premium" and any(
            R.serves(c, truth) and not R.blocked(c, truth, relax_fee=True) for c in R.CARDS if c != R.INF):
        errs.append(f"R10 {card} misses need {truth.need} and no trade-off was offered")
    if card in R.NEEDS_ELIGIBILITY and any(getattr(known, k) is None for k in ("age", "employment", "income")):
        errs.append(f"R11 {card} recommended before checking age/employment/income")
    if card == R.INF and not truth.infinia_invite:
        errs.append("R1 INFINIA without invitation")
    serves = R.NEED_FIT[truth.need].get(card, 0) >= 1 or (truth.upi_must and card in R.UPI_CAPABLE)
    if not serves and not step["fee_relaxed"]:
        # acceptable only if no card that serves the need is open to this customer
        if any(R.NEED_FIT[truth.need].get(c, 0) >= 1 and not R.blocked(c, truth) for c in R.CARDS):
            errs.append(f"R9 {card} does not serve need {truth.need}")
    return asked, step, errs


def main() -> None:
    n = int(sys.argv[sys.argv.index("-n") + 1]) if "-n" in sys.argv else 5000
    rng = random.Random(7)
    truths = []
    for need, spend, fee, upi_must, has_hdfc, prior_pixel in itertools.product(
            R.VALUES["need"], R.SPEND_ORDER, R.VALUES["fee"], [True, False], [True, False], [True, False]):
        truths.append(random_truth(rng, need=need, spend=spend, fee=fee, upi_must=upi_must,
                                   has_hdfc=has_hdfc, prior_pixel=prior_pixel, debt_stress=False))
    truths += [random_truth(rng) for _ in range(n)]

    global VOLUNTEER
    if "--partial" in sys.argv:  # customers who volunteer extra facts / answer several things at once
        VOLUNTEER = 0.5
    fails, cards, qcount, agree, decided = [], Counter(), Counter(), 0, 0
    for t in truths:
        asked, step, errs = check(t, rng)
        if errs:
            fails.append((t, asked, step, errs))
        if step["action"] == "recommend":
            decided += 1
            cards[R.NAMES[step["card"]]] += 1
            qcount[len(asked)] += 1
            full = R.ranked_relaxed(t)[0]
            agree += step["card"] == full[0] or step.get("trade_off") == full[0] or not R.serves(full[0], t)
        else:
            cards[f"({step['action']})"] += 1

    print(f"Simulated customers: {len(truths)}")
    print(f"Rule violations:     {len(fails)}")
    print(f"Same card as with full information (or offered as the trade-off): {agree}/{decided} ({100 * agree / max(decided, 1):.1f}%)")
    print("Questions before recommending: " + ", ".join(f"{k}:{v}" for k, v in sorted(qcount.items())))
    print("Recommended cards: " + ", ".join(f"{k} {v}" for k, v in cards.most_common()))
    kinds = Counter(e.split()[0] for _, _, _, errs in fails for e in errs)
    if fails:
        print("\nViolations by rule:", dict(kinds))
        for t, asked, step, errs in fails[:12]:
            prof = {k: getattr(t, k) for k in SLOTS}
            print(f"  {errs}\n     profile={prof}\n     asked={asked} -> {step.get('card') or step['action']}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
