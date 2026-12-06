"""Answer parser regression cases (English, Hinglish, Hindi). Phrases come from failed test conversations.

  uv run scripts/parse_test.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import recommender as R  # noqa: E402

CASES = [
    ("fee", "Main saalana fee do hazaar paanch sau rupaye tak dene ko taiyaar hoon, usse zyada nahi.", "mid"),
    ("fee", "up to 1000 is fine", "low"),
    ("fee", "five hundred max", "low"),
    ("fee", "no annual fee please", "ltf"),
    ("fee", "I'm fine with ten thousand for top benefits", "premium"),
    ("fee", "लगभग एक हज़ार रुपये तक", "low"),
    ("fee", "ढाई हज़ार तक चलेगा", "mid"),
    ("fee", "I don't want anything high, a small fee is ok", "low"),
    ("spend", "मेरी टेक-होम सैलरी 1,75,000 रुपये महीना है, और मैं कार्ड या पेमेंट्स पर लगभग 15,000 रुपये ही खर्च करता हूँ", "low"),
    ("spend", "I earn 1.2 lakh and spend about 40k a month", "moderate"),
    ("spend", "around 35,000", "moderate"),
    ("spend", "do lakh rupaye mahine", "very_high"),
    ("spend", "bees hazaar", "low"),
    ("spend", "डेढ़ लाख", "very_high"),
    ("spend", "मेरी take-home salary 4,00,000 rupees महीना है।", None),
    ("spend", "My take-home salary is 45,000 rupees per month.", None),
    ("income", "I earn 1.2 lakh and spend about 40k a month", "1l_1_5l"),
    ("income", "sixty thousand a month", "50k_1l"),
    ("income", "12 LPA", "1l_1_5l"),
    ("income", "My income in my tax return is about two million four hundred thousand rupees a year.", "1_5l_2_5l"),
    ("income", "My income in my tax return is about one lakh eight thousand rupees a year.", "below_12k"),
    ("income", "My take-home salary is one hundred seventy five thousand rupees a month.", "1_5l_2_5l"),
    ("income", "मेरी सालाना आय करीब चौबीस लाख रुपये है।", "1_5l_2_5l"),
    ("employment", "मैं एक प्राइवेट कंपनी में सैलरीड हूँ।", "salaried"),
    ("employment", "मैं अपना खुद का बिज़नेस चलाता हूँ।", "self_employed"),
    ("reward", "मुझे अपनी पसंद की कैटेगरी और मर्चेंट चुनने वाला फायदा पसंद है।", "personalised"),
    ("reward", "मुझे रिवॉर्ड पॉइंट्स पसंद हैं जिन्हें मैं रिडीम कर सकूँ।", "points"),
    ("travel_scope", "मैं साल में एक या दो बार ही भारत के भीतर यात्रा करता हूँ।", "domestic"),
    ("travel_scope", "मैं अंतरराष्ट्रीय यात्रा करता हूँ", "international"),
    ("travel_freq", "मैं साल में एक या दो बार ही भारत के भीतर यात्रा करता हूँ।", "occasional"),
    ("travel_freq", "हर महीने", "frequent"),
    ("govt_employee", "मैं एक सरकारी दफ्तर में काम करता हूँ", True),
    ("fee", "मुझे लाइफटाइम फ्री कार्ड चाहिए", "ltf"),
    ("has_hdfc", "जी नहीं, मेरे पास अभी कोई HDFC Bank credit card नहीं है।", False),
    ("has_hdfc", "जी हाँ, मेरे पास HDFC Millennia है", True),
    ("upi_must", "Ji nahi, zaroori nahi hai", False),
    ("has_hdfc", "मेरे पास पहले से HDFC Regalia Gold क्रेडिट कार्ड है।", True),
    ("has_hdfc", "मैंने पहले कभी HDFC PIXEL कार्ड नहीं रखा है।", None),
    ("prior_pixel", "मैंने पहले कभी HDFC PIXEL कार्ड नहीं रखा है।", False),
    ("prior_pixel", "नहीं, मेरे पास पहले कभी HDFC PIXEL कार्ड नहीं रहा।", False),
    ("prior_pixel", "Haan, mere paas PIXEL Go tha, maine band kar diya", True),
    ("has_hdfc", "Mere paas HDFC Millennia hai", True),
    ("has_hdfc", "I have no INFINIA invitation.", None),
    ("spend", "मुझे सालाना फीस लगभग एक हज़ार रुपये तक चलने में कोई परेशानी नहीं है।", None),
    ("spend", "मैं सालाना दस हज़ार rupees या उससे ज़्यादा की fee भी खुशी से दे सकता हूँ।", None),
    ("has_hdfc", "Mere paas koi HDFC card nahi hai", False),
    ("income", "मेरी take-home salary अठाईस हज़ार रुपये महीना है।", "25k_35k"),
    ("upi_must", "I do not need UPI on the credit card at all.", False),
    ("age", "Meri umar painsath saal hai.", "61_65"),
    ("age", "मेरी उम्र अड़तीस साल है", "21_40"),
    ("age", "मैं पैंसठ साल का हूँ।", "61_65"),
    ("age", "I am twenty-nine", "21_40"),
    ("age", "umar 45 saal", "41_60"),
    ("age", "मेरी उम्र सड़सठ साल है।", "over_65"),
    ("age", "Meri umar taintis saal hai.", "21_40"),
]


def main() -> None:
    bad = 0
    for slot, text, want in CASES:
        if slot in R.YES_NO_SLOTS:
            p = R.Profile(need="upi")
            p.asked.append(slot)
            R.auto_fill(p, text)
            got = getattr(p, slot)
        else:
            got = R.parse_answer(slot, text, "salaried")
        if got != want:
            bad += 1
            print(f"FAIL {slot}: {text!r} -> {got}, expected {want}")
    print(f"{len(CASES) - bad}/{len(CASES)} parser cases pass")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
