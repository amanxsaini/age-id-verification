#!/usr/bin/env python3
"""
Offline OCR evaluation on text samples (no images required).

Usage:
    python scripts/evaluate_ocr.py

Add redacted/synthetic ID text samples to SAMPLE_TEXTS below.
"""

from core.pipeline.ocr import find_dob_in_text

# Synthetic text snippets — never use real Aadhar data here.
SAMPLE_TEXTS = [
    ("english_dob", "Name: Test User\nDate of Birth: 15/03/2000\nUID: XXXX", True),
    ("dob_dashes", "DOB: 01-06-1999", True),
    ("no_dob", "This card has no date on it.", False),
    ("fallback_date", "Random line with 22/11/2001 embedded", True),
]


def main() -> None:
    correct = 0
    print("OCR date-extraction evaluation (regex layer)\n")
    print(f"{'Sample':<20} {'Expected':<10} {'Found':<10} {'Pass'}")
    print("-" * 55)

    for name, text, should_find in SAMPLE_TEXTS:
        dob, _ = find_dob_in_text(text)
        found = dob is not None
        passed = found == should_find
        correct += int(passed)
        print(f"{name:<20} {str(should_find):<10} {str(found):<10} {'OK' if passed else 'FAIL'}")

    accuracy = correct / len(SAMPLE_TEXTS) * 100
    print("-" * 55)
    print(f"Accuracy: {correct}/{len(SAMPLE_TEXTS)} ({accuracy:.0f}%)")


if __name__ == "__main__":
    main()
