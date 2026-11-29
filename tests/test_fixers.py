"""Unit tests for the fixers: BaseFixer, ImputeFixer, DropFixer and ClipFixer.

The tests follow Section 5.4 of Narrative Report 1. Every fixer must:

* handle only the issue kinds listed in ``HANDLES``,
* return a NEW DataFrame and never change the one it was given,
* raise ``TypeError`` for the wrong type and ``ValueError`` for a bad value,
* explain what it does in one plain-English sentence.

Issues are built the way the detectors will build them (a ``column``, a
``count``, and the ``details`` the fixer reads). The last tests check that the
fixers work inside a real ``CleaningSession``.

Run from the repository root with:  python -m pytest
"""

import numpy as np
import pandas as pd
import pytest

import MendData
from MendData.fixers import BaseFixer, ClipFixer, DropFixer, ImputeFixer
from MendData.issue import Issue
from MendData.session import CleaningSession


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def make_df():
    """Numbers with two missing ages, text with one missing city, one big score."""
    return pd.DataFrame(
        {
            "age": [20.0, np.nan, 30.0, 40.0, np.nan],
            "city": ["a", "b", None, "b", "b"],
            "score": [1, 2, 3, 100, 4],
        }
    )


def missing(column="age", count=2):
    """A 'missing' issue for ``column``."""
    return Issue(column, Issue.MISSING, count=count, severity=0.4)


def duplicate(subset=None, count=1):
    """A row-level 'duplicate' issue, as DuplicateDetector builds it."""
    return Issue(None, Issue.DUPLICATE, count=count, severity=0.2,
                 details={"subset": subset})


def outlier(column="score", lower=0.0, upper=10.0, count=1):
    """An 'outlier' issue with the bounds a detector worked out."""
    return Issue(column, Issue.OUTLIER, count=count, severity=0.2,
                 details={"method": "iqr", "lower": lower, "upper": upper})


# Every fixer with an issue it can fix, and every fixer with one it cannot.
VALID_PAIRS = [
    (ImputeFixer(), missing()),
    (DropFixer(), missing()),
    (DropFixer(), duplicate()),
    (ClipFixer(), outlier()),
]
UNSUPPORTED_PAIRS = [
    (ImputeFixer(), duplicate()),
    (ImputeFixer(), outlier()),
    (DropFixer(), outlier()),
    (ClipFixer(), missing()),
    (ClipFixer(), duplicate()),
]


class MinimalFixer(BaseFixer):
    """The smallest valid subclass of BaseFixer."""

    HANDLES = (Issue.MISSING,)

    def fix(self, data, issue):
        return data.copy()

    def explain(self, issue):
        return "Do nothing."


# ----------------------------------------------------------------------
# BaseFixer (abstract class)
# ----------------------------------------------------------------------
def test_base_fixer_cannot_be_created_directly():
    with pytest.raises(TypeError, match="abstract"):
        BaseFixer("anything")


def test_a_subclass_must_implement_fix_and_explain():
    class OnlyFix(BaseFixer):
        def fix(self, data, issue):
            return data

    class OnlyExplain(BaseFixer):
        def explain(self, issue):
            return "text"

    with pytest.raises(TypeError, match="abstract"):
        OnlyFix("x")
    with pytest.raises(TypeError, match="abstract"):
        OnlyExplain("x")
    assert MinimalFixer("x").strategy == "x"


@pytest.mark.parametrize("bad", [None, 3, ["drop"]])
def test_strategy_must_be_a_string(bad):
    with pytest.raises(TypeError, match="strategy"):
        MinimalFixer(bad)


@pytest.mark.parametrize("bad", ["", "   "])
def test_strategy_must_not_be_blank(bad):
    with pytest.raises(ValueError, match="empty"):
        MinimalFixer(bad)


def test_strategy_is_a_read_only_property():
    fixer = MinimalFixer("drop")
    assert fixer.strategy == "drop"
    with pytest.raises(AttributeError):
        fixer.strategy = "other"


def test_handles_is_empty_on_the_base_class_and_decides_can_fix():
    assert BaseFixer.HANDLES == ()
    fixer = MinimalFixer("x")
    assert fixer.can_fix(missing()) is True
    assert fixer.can_fix(duplicate()) is False


def test_can_fix_rejects_things_that_are_not_issues():
    with pytest.raises(TypeError, match="Issue"):
        MinimalFixer("x").can_fix("missing")


# ----------------------------------------------------------------------
# Behaviour every fixer shares (polymorphism through BaseFixer)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("fixer_class", [ImputeFixer, DropFixer, ClipFixer])
def test_every_fixer_is_a_base_fixer_with_valid_handles(fixer_class):
    fixer = fixer_class()
    assert isinstance(fixer, BaseFixer)
    assert isinstance(fixer.strategy, str) and fixer.strategy
    assert len(fixer.HANDLES) > 0
    assert all(kind in Issue.KINDS for kind in fixer.HANDLES)


def test_handles_match_the_contract():
    assert ImputeFixer.HANDLES == ("missing",)
    assert DropFixer.HANDLES == ("missing", "duplicate")
    assert ClipFixer.HANDLES == ("outlier",)
    assert DropFixer().strategy == "drop"
    assert ClipFixer().strategy == "clip"


@pytest.mark.parametrize("fixer, issue", VALID_PAIRS)
def test_can_fix_is_true_for_the_kinds_a_fixer_handles(fixer, issue):
    assert fixer.can_fix(issue) is True


@pytest.mark.parametrize("fixer, issue", UNSUPPORTED_PAIRS)
def test_can_fix_is_false_for_other_kinds(fixer, issue):
    assert fixer.can_fix(issue) is False


@pytest.mark.parametrize("fixer, issue", UNSUPPORTED_PAIRS)
def test_fix_and_explain_refuse_kinds_they_do_not_handle(fixer, issue):
    with pytest.raises(ValueError, match="cannot fix"):
        fixer.fix(make_df(), issue)
    with pytest.raises(ValueError, match="cannot explain"):
        fixer.explain(issue)


@pytest.mark.parametrize("fixer, issue", VALID_PAIRS)
def test_fix_returns_a_new_dataframe_and_never_changes_the_input(fixer, issue):
    df = make_df()
    before = df.copy()
    result = fixer.fix(df, issue)
    assert isinstance(result, pd.DataFrame)
    assert result is not df
    pd.testing.assert_frame_equal(df, before)


def test_fix_returns_a_new_dataframe_even_when_there_is_nothing_to_do():
    all_missing = pd.DataFrame({"a": [np.nan, np.nan]})
    no_duplicates = pd.DataFrame({"a": [1, 2]})
    in_range = pd.DataFrame({"a": [1, 2]})
    cases = [
        (ImputeFixer(), all_missing, missing("a", 2)),
        (DropFixer(), no_duplicates, duplicate()),
        (ClipFixer(), in_range, outlier("a", 0.0, 10.0)),
    ]
    for fixer, df, issue in cases:
        result = fixer.fix(df, issue)
        assert result is not df
        pd.testing.assert_frame_equal(result, df, check_dtype=False)


@pytest.mark.parametrize("fixer, issue", VALID_PAIRS)
def test_fix_rejects_arguments_of_the_wrong_type(fixer, issue):
    with pytest.raises(TypeError, match="DataFrame"):
        fixer.fix("not a frame", issue)
    with pytest.raises(TypeError, match="Issue"):
        fixer.fix(make_df(), "not an issue")
    with pytest.raises(TypeError, match="Issue"):
        fixer.explain("not an issue")


@pytest.mark.parametrize("fixer, issue", VALID_PAIRS)
def test_explain_is_one_plain_english_sentence(fixer, issue):
    text = fixer.explain(issue)
    assert isinstance(text, str)
    assert text.endswith(".")
    assert "\n" not in text
    if issue.column is not None:
        assert f"'{issue.column}'" in text


def test_fixers_are_exported_from_the_package():
    assert MendData.BaseFixer is BaseFixer
    assert MendData.ImputeFixer is ImputeFixer
    assert MendData.DropFixer is DropFixer
    assert MendData.ClipFixer is ClipFixer


# ----------------------------------------------------------------------
# ImputeFixer
# ----------------------------------------------------------------------
def test_impute_default_strategy_is_median():
    assert ImputeFixer().strategy == "median"
    assert ImputeFixer.VALID_STRATEGIES == ("mean", "median", "mode")


def test_impute_median_fills_missing_numbers_with_the_median():
    df = pd.DataFrame({"a": [10.0, np.nan, 20.0, 90.0]})
    result = ImputeFixer("median").fix(df, missing("a", 1))
    assert result["a"].tolist() == [10.0, 20.0, 20.0, 90.0]


def test_impute_mean_fills_missing_numbers_with_the_mean():
    df = pd.DataFrame({"a": [10.0, np.nan, 20.0, 90.0]})
    result = ImputeFixer("mean").fix(df, missing("a", 1))
    assert result["a"].tolist() == [10.0, 40.0, 20.0, 90.0]


def test_impute_mode_fills_with_the_most_common_value():
    df = pd.DataFrame({"a": [1.0, 1.0, 2.0, np.nan]})
    result = ImputeFixer("mode").fix(df, missing("a", 1))
    assert result["a"].tolist() == [1.0, 1.0, 2.0, 1.0]


def test_impute_mode_picks_the_smallest_value_when_there_is_a_tie():
    df = pd.DataFrame({"a": [2.0, 2.0, 1.0, 1.0, np.nan]})
    assert ImputeFixer("mode").fix(df, missing("a", 1))["a"].tolist()[-1] == 1.0


@pytest.mark.parametrize("strategy", ["mean", "median", "mode"])
def test_impute_text_columns_use_the_mode_whatever_the_strategy(strategy):
    result = ImputeFixer(strategy).fix(make_df(), missing("city", 1))
    assert result["city"].tolist() == ["a", "b", "b", "b", "b"]


def test_impute_changes_only_the_missing_values_of_the_issue_column():
    df = make_df()
    result = ImputeFixer().fix(df, missing("age"))
    assert result["age"].tolist() == [20.0, 30.0, 30.0, 40.0, 30.0]
    pd.testing.assert_frame_equal(result[["city", "score"]], df[["city", "score"]])


def test_impute_with_nothing_to_learn_from_returns_the_data_unchanged():
    df = pd.DataFrame({"a": [np.nan, np.nan, np.nan]})
    for strategy in ImputeFixer.VALID_STRATEGIES:
        result = ImputeFixer(strategy).fix(df, missing("a", 3))
        assert result["a"].isna().all()


@pytest.mark.parametrize("bad", ["average", "", "MEAN", "drop"])
def test_impute_rejects_an_unknown_strategy(bad):
    with pytest.raises(ValueError, match="strategy"):
        ImputeFixer(bad)


@pytest.mark.parametrize("bad", [None, 1, ["mean"]])
def test_impute_strategy_must_be_a_string(bad):
    with pytest.raises(TypeError, match="strategy"):
        ImputeFixer(bad)


def test_impute_rejects_a_column_that_is_not_in_the_data():
    with pytest.raises(ValueError, match="not present"):
        ImputeFixer().fix(make_df(), missing("nope"))


def test_impute_explain_names_the_count_the_column_and_the_strategy():
    text = ImputeFixer("mean").explain(missing("age", 12))
    assert "12" in text
    assert "'age'" in text
    assert "mean" in text
    assert text.endswith(".")


# ----------------------------------------------------------------------
# DropFixer
# ----------------------------------------------------------------------
def test_drop_removes_rows_missing_a_value_in_the_issue_column_only():
    df = make_df()  # age is missing in rows 1 and 4, city only in row 2
    result = DropFixer().fix(df, missing("age"))
    assert result.index.tolist() == [0, 2, 3]  # row 2 stays: its city is missing, not its age
    assert result["age"].notna().all()


def test_drop_rejects_a_missing_issue_for_a_column_that_is_not_in_the_data():
    with pytest.raises(ValueError, match="not present"):
        DropFixer().fix(make_df(), missing("nope"))


def make_duplicates_df():
    return pd.DataFrame({"id": [1, 1, 2, 2, 3], "x": ["a", "a", "b", "c", "d"]})


def test_drop_removes_exact_duplicate_rows_and_keeps_the_first():
    result = DropFixer().fix(make_duplicates_df(), duplicate())
    assert result.index.tolist() == [0, 2, 3, 4]


@pytest.mark.parametrize("subset", [["id"], ("id",)])
def test_drop_compares_only_the_subset_columns(subset):
    result = DropFixer().fix(make_duplicates_df(), duplicate(subset))
    assert result.index.tolist() == [0, 2, 4]


def test_drop_treats_a_missing_subset_key_like_none():
    issue = Issue(None, Issue.DUPLICATE, count=1, severity=0.2)  # no details at all
    result = DropFixer().fix(make_duplicates_df(), issue)
    assert result.index.tolist() == [0, 2, 3, 4]


@pytest.mark.parametrize("bad_subset", ["id", 5, {"id"}, b"id"])
def test_drop_rejects_a_subset_that_is_not_a_list_or_tuple(bad_subset):
    with pytest.raises(ValueError, match="list/tuple"):
        DropFixer().fix(make_duplicates_df(), duplicate(bad_subset))


def test_drop_rejects_a_subset_with_unknown_columns():
    with pytest.raises(ValueError, match="not found"):
        DropFixer().fix(make_duplicates_df(), duplicate(["id", "nope"]))


def test_drop_explain_for_each_kind():
    assert DropFixer().explain(missing("age")) == "Drop rows with missing values in 'age'."
    text = DropFixer().explain(duplicate(count=7))
    assert "7" in text and "duplicate" in text and text.endswith(".")


# ----------------------------------------------------------------------
# ClipFixer
# ----------------------------------------------------------------------
def test_clip_limits_values_to_the_bounds_the_detector_found():
    df = pd.DataFrame({"p": [1.0, 5.0, 20.0, -3.0, np.nan]})
    result = ClipFixer().fix(df, outlier("p", lower=0.0, upper=10.0))
    expected = [1.0, 5.0, 10.0, 0.0, np.nan]
    assert result["p"].tolist()[:4] == expected[:4]
    assert np.isnan(result["p"].iloc[4])  # missing values stay missing


def test_clip_works_on_integer_columns_and_leaves_other_columns_alone():
    df = make_df()
    result = ClipFixer().fix(df, outlier("score", 0.0, 10.0))
    assert result["score"].tolist() == [1, 2, 3, 10, 4]
    pd.testing.assert_frame_equal(result[["age", "city"]], df[["age", "city"]])


def test_clip_accepts_equal_bounds_integers_and_numpy_numbers():
    df = pd.DataFrame({"p": [1.0, 5.0, 20.0]})
    flat = ClipFixer().fix(df, outlier("p", lower=4, upper=4))
    assert flat["p"].tolist() == [4.0, 4.0, 4.0]
    numpy_bounds = ClipFixer().fix(df, outlier("p", np.float64(0), np.int64(10)))
    assert numpy_bounds["p"].tolist() == [1.0, 5.0, 10.0]


BAD_BOUNDS = [
    {},
    {"lower": 0.0},
    {"upper": 10.0},
    {"lower": None, "upper": 10.0},
    {"lower": "a", "upper": 10.0},
    {"lower": True, "upper": 10.0},
    {"lower": float("nan"), "upper": 10.0},
    {"lower": 0.0, "upper": float("inf")},
    {"lower": 5.0, "upper": 1.0},
]


@pytest.mark.parametrize("details", BAD_BOUNDS)
def test_clip_rejects_missing_or_invalid_bounds(details):
    issue = Issue("score", Issue.OUTLIER, count=1, severity=0.2, details=details)
    with pytest.raises(ValueError):
        ClipFixer().fix(make_df(), issue)
    with pytest.raises(ValueError):
        ClipFixer().explain(issue)


def test_clip_rejects_columns_that_are_not_numeric():
    df = make_df()
    df["flag"] = [True, False, True, False, True]
    for column in ("city", "flag"):
        with pytest.raises(ValueError, match="numeric"):
            ClipFixer().fix(df, outlier(column, 0.0, 1.0))


def test_clip_rejects_a_column_that_is_not_in_the_data():
    with pytest.raises(ValueError, match="not present"):
        ClipFixer().fix(make_df(), outlier("nope"))


def test_clip_explain_names_the_column_and_both_bounds():
    text = ClipFixer().explain(outlier("score", lower=1.5, upper=9.0))
    assert "'score'" in text
    assert "1.5" in text and "9.0" in text
    assert text.endswith(".")


# ----------------------------------------------------------------------
# The fixers inside a real CleaningSession
# ----------------------------------------------------------------------
class StubDetector:
    """Returns the issues it was given."""

    def __init__(self, *issues):
        self._issues = list(issues)

    def detect(self, data):
        return list(self._issues)


class StubScorer:
    """The session only needs compare() to exist."""

    def compare(self, before, after):
        return {"before": 0, "after": 0, "change": 0}


class StubLog:
    """Keeps (step, reason, affected) tuples."""

    def __init__(self):
        self.entries = []

    def record(self, step, reason, affected=0):
        self.entries.append((step, reason, affected))

    def export(self):
        return "\n".join(entry[0] for entry in self.entries)

    def __len__(self):
        return len(self.entries)


def make_session(df, *issues, log=None):
    return CleaningSession(
        df,
        detectors=[StubDetector(*issues)],
        fixers={
            Issue.MISSING: ImputeFixer("median"),
            Issue.DUPLICATE: DropFixer(),
            Issue.OUTLIER: ClipFixer(),
        },
        scorer=StubScorer(),
        log=StubLog() if log is None else log,
    )


def make_session_df():
    return pd.DataFrame(
        {
            "age": [20.0, np.nan, 30.0, 40.0, 20.0, 20.0],
            "score": [1, 2, 3, 100, 1, 1],
        }
    )


SESSION_ISSUES = (
    Issue(None, Issue.DUPLICATE, count=2, severity=0.35, details={"subset": None}),
    Issue("age", Issue.MISSING, count=1, severity=0.2),
    Issue("score", Issue.OUTLIER, count=1, severity=0.1,
          details={"method": "iqr", "lower": 0.0, "upper": 10.0}),
)


def test_fix_all_runs_the_real_fixers_in_ranked_order():
    log = StubLog()
    session = make_session(make_session_df(), *SESSION_ISSUES, log=log)
    result = session.fix_all()

    # Duplicates go first (worst), so the median is taken from the 4 rows that are left.
    expected = pd.DataFrame({"age": [20.0, 30.0, 30.0, 40.0], "score": [1, 2, 3, 10]})
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)

    steps = [entry[0] for entry in log.entries[1:]]  # entry 0 is the scan
    assert steps == [
        DropFixer().explain(SESSION_ISSUES[0]),
        ImputeFixer("median").explain(SESSION_ISSUES[1]),
        ClipFixer().explain(SESSION_ISSUES[2]),
    ]
    assert [entry[2] for entry in log.entries[1:]] == [2, 1, 1]  # rows dropped / cells changed


def test_each_fixer_step_can_be_undone():
    df = make_session_df()
    session = make_session(df, *SESSION_ISSUES)
    session.fix_all()
    for _ in range(3):
        session.undo()
    pd.testing.assert_frame_equal(session.data, df)
    assert len(session.issues) == 3


def test_a_fixer_given_to_fix_overrides_the_default():
    session = make_session(make_session_df(), SESSION_ISSUES[1])
    result = session.fix(SESSION_ISSUES[1], ImputeFixer("mean"))
    assert result["age"].iloc[1] == pytest.approx(26.0)  # mean of 20, 30, 40, 20, 20
