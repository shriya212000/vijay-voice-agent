"""Deterministic checks for lead details (no AI involved).

Indian mobile number rules applied:
  1. Spoken digits are converted first: "nine eight double seven...", "नौ आठ...",
     "nau aath...", Devanagari digits (९८७...).
  2. Country code / trunk prefix removed: +91, 91 (12 digits), 0 (11 digits).
  3. Exactly 10 digits must remain.
  4. Must start with 6, 7, 8 or 9 (Indian mobile series; landlines and
     1-5 starts are not mobile numbers).
  5. Not an obvious dummy: all the same digit (9999999999), a straight
     run (6789012345, 9876543210), or one digit repeated 8+ times.

Name rules: 2 to 50 characters, letters (English or Hindi script) with spaces,
dots, hyphens or apostrophes only, at least 2 letters, no digits.
"""

import re

_WORD_DIGITS = {
    # English
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # Hindi in Devanagari
    "शून्य": "0", "जीरो": "0", "ज़ीरो": "0", "एक": "1", "दो": "2", "तीन": "3", "चार": "4",
    "पांच": "5", "पाँच": "5", "छह": "6", "छः": "6", "छे": "6", "सात": "7", "आठ": "8", "नौ": "9",
    # Hindi in Roman script (Hinglish)
    "shunya": "0", "ek": "1", "do": "2", "teen": "3", "char": "4", "chaar": "4",
    "paanch": "5", "panch": "5", "chhe": "6", "che": "6", "chah": "6", "saat": "7",
    "aath": "8", "nau": "9",
}
_REPEAT = {"double": 2, "triple": 3, "डबल": 2, "ट्रिपल": 3}
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def spoken_to_digits(text: str) -> str:
    """'nine eight double seven 6 5' -> '987765'. Keeps any digits already present."""
    text = text.translate(_DEVANAGARI_DIGITS).lower()
    # split on spaces/punctuation only, so Hindi words keep their vowel signs (नौ, पांच)
    tokens = re.findall(r"\d+|[^\s\d,.;:!?+\-()/]+", text)
    out, repeat = [], 1
    for tok in tokens:
        if tok in _REPEAT:
            repeat = _REPEAT[tok]
            continue
        if tok.isdigit():
            digits = tok
        elif tok in _WORD_DIGITS:
            digits = _WORD_DIGITS[tok]
        else:
            continue  # filler words: "my", "number", "is", "plus"...
        out.append(digits[0] * repeat + digits[1:])
        repeat = 1
    return "".join(out)


def validate_indian_mobile(raw: str) -> tuple[bool, str]:
    """Return (True, '9876501234') or (False, 'reason to tell the customer')."""
    digits = spoken_to_digits(raw)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]

    if len(digits) != 10:
        return False, f"I heard {len(digits)} digits, but an Indian mobile number has exactly 10 digits."
    if digits[0] not in "6789":
        return False, "Indian mobile numbers start with 6, 7, 8 or 9, and this one does not."
    if len(set(digits)) == 1:
        return False, "That looks like a placeholder number, not a real mobile number."
    steps = {(int(b) - int(a)) % 10 for a, b in zip(digits, digits[1:])}
    if steps in ({1}, {9}):
        return False, "That looks like a sequence of digits, not a real mobile number."
    if max(digits.count(d) for d in set(digits)) >= 8:
        return False, "That looks like a placeholder number, not a real mobile number."
    return True, digits


def validate_name(raw: str) -> tuple[bool, str]:
    """Return (True, 'Cleaned Name') or (False, 'reason')."""
    name = re.sub(r"\s+", " ", raw).strip(" .,-")
    if any(ch.isdigit() for ch in name.translate(_DEVANAGARI_DIGITS)):
        return False, "A name should not contain numbers."
    if not 2 <= len(name) <= 50:
        return False, "Please share the full name, between 2 and 50 characters."
    # letters (any script, incl. Devanagari vowel signs), spaces, dot, hyphen, apostrophe
    if not re.fullmatch(r"[^\W\d_](?:[^\W\d_]|[ऀ-ॿ]|[ .'\-])*", name):
        return False, "A name can only contain letters, spaces, dots or hyphens."
    if sum(ch.isalpha() for ch in name) < 2:
        return False, "Please share the full name."
    return True, name.title() if name.isascii() else name


def speakable_phone(digits: str) -> str:
    """'9876501234' -> '98765 01234' for an easy read-back."""
    return f"{digits[:5]} {digits[5:]}"


if __name__ == "__main__":
    cases = [
        "9876501234", "+91 98765 01234", "098765 01234", "nine eight seven six five zero one two three four",
        "nau aath saat chhe paanch shunya ek do teen char", "नौ आठ सात छह पांच शून्य एक दो तीन चार",
        "९८७६५०१२३४", "nine eight double seven six five four three two one", "98765 0123", "5876501234",
        "9999999999", "9876543210", "6789012345", "9999999998", "1234567890", "my number is 70451 22389",
    ]
    for c in cases:
        print(f"{c!r:58} -> {validate_indian_mobile(c)}")
    for n in ["shriya pati", "Rahul K. Sharma", "विजय कुमार", "R", "Rahul123", "@@", "D'Souza", "  amit  "]:
        print(f"{n!r:20} -> {validate_name(n)}")
