from datetime import date
from unittest.mock import patch

from core.pipeline.ocr import calculate_age, find_dob_in_text


class TestFindDobInText:
    def test_english_dob_keyword_with_slashes(self):
        text = "Name: John Doe\nDate of Birth: 15/03/2000\nAddress: Example"
        dob, confidence = find_dob_in_text(text)
        assert dob == date(2000, 3, 15)
        assert confidence == 0.9

    def test_dob_keyword_with_dashes(self):
        text = "DOB: 01-06-1999"
        dob, confidence = find_dob_in_text(text)
        assert dob == date(1999, 6, 1)
        assert confidence == 0.9

    def test_general_date_fallback(self):
        text = "Some random text 22/11/2001 more text"
        dob, confidence = find_dob_in_text(text)
        assert dob == date(2001, 11, 22)
        assert confidence == 0.6

    def test_no_date_returns_none(self):
        dob, confidence = find_dob_in_text("No dates here at all.")
        assert dob is None
        assert confidence == 0.0


class TestCalculateAge:
    def test_age_before_birthday_this_year(self):
        dob = date(2000, 12, 31)
        with patch("core.pipeline.ocr.datetime") as mock_dt:
            mock_dt.today.return_value = __import__("datetime").datetime(2026, 5, 30)
            assert calculate_age(dob) == 25

    def test_age_after_birthday_this_year(self):
        dob = date(2000, 1, 1)
        with patch("core.pipeline.ocr.datetime") as mock_dt:
            mock_dt.today.return_value = __import__("datetime").datetime(2026, 5, 30)
            assert calculate_age(dob) == 26
