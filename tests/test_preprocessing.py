import pandas as pd
import pytest

from preprocessing import clean_series, clean_text, strip_emoticons


def test_default_cleaning():
    assert clean_text("This was <br/>AMAZING!!! See http://example.com   10/10") == "this was amazing!!! see 10/10"


def test_punctuation_and_numbers_are_optional():
    assert clean_text("Great, 10/10!", remove_punct=True, remove_numbers=True) == "great"


def test_tweet_options():
    text = "@bob I love #Python at www.python.org"
    assert clean_text(text, remove_mentions=True, remove_hashtag_symbol=True) == "i love python at"
    assert clean_text(text).startswith("@bob")


def test_negations_survive_cleaning():
    assert clean_text("I do NOT like it, don't go") == "i do not like it, don't go"


@pytest.mark.parametrize("text", ["", "   ", "<br/>", "http://example.com"])
def test_nothing_left(text):
    assert clean_text(text) == ""


def test_clean_series_handles_non_strings():
    assert clean_series(pd.Series(["A  B", 12])).tolist() == ["a b", "12"]


@pytest.mark.parametrize("emoticon", [":)", ":(", ":-)", ":-((", ":'(", ": )", ": (", "=)", ";)", ":D", "xD", "(:", "<3", ":)))"])
def test_emoticons_are_removed(emoticon):
    assert strip_emoticons(f"see you {emoticon}") == "see you"
    assert strip_emoticons(f"hi {emoticon} there") == "hi there"


def test_emoticon_glued_to_a_word():
    assert strip_emoticons("good:)") == "good"


@pytest.mark.parametrize("text", ["at 8:30 (pm)", "see https://t.co/abc", "ratio 3:2", "cost: (50)", "a fax", "😂 nice"])
def test_ordinary_text_is_left_alone(text):
    assert strip_emoticons(text) == text
