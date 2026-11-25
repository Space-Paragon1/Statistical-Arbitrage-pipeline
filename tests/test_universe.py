"""Point-in-time index membership reconstruction (offline, synthetic tables)."""

from __future__ import annotations

import pandas as pd
import pytest

from sarb.data.universe import (
    fetch_sp500_wikipedia,
    membership_coverage,
    membership_matrix,
    parse_sp500_tables,
    yahoo_symbol,
)


def wiki_html() -> str:
    current = pd.DataFrame(
        {
            "Symbol": ["AAA", "BBB", "CCC", "BRK.B"],
            "Security": ["A Co", "B Co", "C Co", "Berkshire"],
            "Date added": ["2000-01-03", "2015-06-01", "2018-01-02", "2010-02-16"],
        }
    )
    changes = pd.DataFrame(
        {
            ("Effective Date", "Effective Date"): [
                "January 2, 2018",
                "June 1, 2015",
                "January 2, 2009",
            ],
            ("Added", "Ticker"): ["CCC", "BBB", "YYY"],
            ("Added", "Security"): ["C Co", "B Co", "Y Co"],
            ("Removed", "Ticker"): ["ZZZ", "XXX[3]", "CCC"],
            ("Removed", "Security"): ["Z Co", "X Co", "C Co"],
            ("Reason", "Reason"): ["r", "r", "r"],
        }
    )
    return current.to_html(index=False) + changes.to_html(index=False)


def test_parse_tables_normalises_symbols():
    current, changes = parse_sp500_tables(wiki_html())
    assert list(current["symbol"]) == ["AAA", "BBB", "CCC", "BRK-B"]
    assert list(changes["removed"]) == ["CCC", "XXX", "ZZZ"]  # sorted by date, footnote stripped
    assert changes["date"].is_monotonic_increasing


def test_membership_walks_the_change_log_backwards():
    current, changes = parse_sp500_tables(wiki_html())
    dates = pd.to_datetime(["1999-06-01", "2008-06-02", "2012-06-01", "2016-06-01", "2020-06-01"])
    m = membership_matrix(current, changes, dates)

    def members(d: str) -> set[str]:
        row = m.loc[pd.Timestamp(d)]
        return set(row.index[row])

    # AAA joined 2000 (date added, no log entry); BRK-B joined 2010. ZZZ's removal
    # is logged but its addition is not, so it counts as a member before 2018.
    assert members("1999-06-01") == {"CCC", "XXX", "ZZZ"}
    # CCC left in 2009 and re-joined in 2018 (replacing ZZZ).
    assert members("2008-06-02") == {"AAA", "CCC", "XXX", "ZZZ"}
    # YYY's later removal is not logged and it is not a current member, so it is
    # (correctly, given the data) unknown after 2009: the log is the only source.
    assert members("2012-06-01") == {"AAA", "XXX", "BRK-B", "ZZZ"}
    assert members("2016-06-01") == {"AAA", "BBB", "BRK-B", "ZZZ"}
    assert members("2020-06-01") == {"AAA", "BBB", "CCC", "BRK-B"}


def test_yahoo_symbol():
    assert yahoo_symbol(" brk.b ") == "BRK-B"


def test_coverage_counts_members_with_data():
    m = pd.DataFrame({"A": [True, True], "B": [True, False]}, index=[0, 1])
    has = pd.DataFrame({"A": [True, True], "B": [False, False]}, index=[0, 1])
    cov = membership_coverage(m, has)
    assert list(cov["members"]) == [2, 1]
    assert list(cov["missing_frac"]) == [0.5, 0.0]


def test_fetch_uses_cache(tmp_path):
    (tmp_path / "wiki_sp500_7.html").write_text(wiki_html(), encoding="utf-8")
    html = fetch_sp500_wikipedia(revision=7, cache_dir=tmp_path)
    assert "BRK.B" in html


def test_parse_rejects_unrelated_html():
    with pytest.raises(ValueError):
        parse_sp500_tables(pd.DataFrame({"x": [1]}).to_html())
