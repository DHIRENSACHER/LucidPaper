from pdf_pipeline.sentences import split_sentences


def test_basic_split():
    assert split_sentences("First one. Second one! Third one?") == [
        "First one.", "Second one!", "Third one?"
    ]


def test_does_not_split_on_academic_abbreviations():
    text = "Smith et al. proposed this, e.g. for parsing. It works, i.e. it converges."
    assert split_sentences(text) == [
        "Smith et al. proposed this, e.g. for parsing.",
        "It works, i.e. it converges.",
    ]


def test_numbered_references_and_initials():
    text = "See Fig. 3 and Eq. (2) for details. Work by J. Smith followed. The answer is no. We stop."
    assert split_sentences(text) == [
        "See Fig. 3 and Eq. (2) for details.",
        "Work by J. Smith followed.",
        "The answer is no.",
        "We stop.",
    ]


def test_decimals_and_lowercase_continuations_stay_together():
    assert split_sentences("Accuracy rose to 91.5 percent. vs. the baseline it is better.") == [
        "Accuracy rose to 91.5 percent. vs. the baseline it is better."
    ]


def test_quotes_brackets_and_etc():
    text = 'He said "Stop." Then left. Apples, pears, etc. The end. (Results follow.) Done.'
    assert split_sentences(text) == [
        'He said "Stop."', "Then left.", "Apples, pears, etc.", "The end.",
        "(Results follow.)", "Done.",
    ]


def test_whitespace_and_empty():
    assert split_sentences("   ") == []
    assert split_sentences("No terminator\n here") == ["No terminator here"]
