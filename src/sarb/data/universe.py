"""Point-in-time S&P 500 membership, to limit survivorship bias.

Backtesting on *today's* index members silently assumes you knew in 2010 which
companies would still be large in 2025. This module rebuilds historical
membership from Wikipedia's list of S&P 500 companies: the current constituents
(with their "date added") plus the log of index changes, walked backwards in time.

Provenance and limits
---------------------
* Source: a pinned revision of the Wikipedia article (``WIKI_REVISION``), so the
  universe is reproducible. Wikipedia text is CC BY-SA; only the derived ticker
  dates are used and nothing is redistributed.
* The change log is curated, not exhaustive. Reconstructed membership is about
  95% complete in 2010 and essentially complete from 2018 on; the gaps are mostly
  removed companies whose removal was never logged. :func:`membership_coverage`
  reports the count per date so the gap is visible rather than assumed away.
* Companies that later delisted usually have no Yahoo price history, so they drop
  out at the data stage. That residual survivorship bias is reported, not fixed.
"""

from __future__ import annotations

import re
import urllib.request
from io import StringIO
from pathlib import Path

import pandas as pd

from sarb.data.ingest import DEFAULT_CACHE_DIR

WIKI_TITLE = "List_of_S%26P_500_companies"
# 2026-08-10: the last revision before the change-log table was removed from the page.
WIKI_REVISION = 1368675864
USER_AGENT = "sarb-research/0.3 (statistical arbitrage research; python urllib)"


def yahoo_symbol(ticker: str) -> str:
    """Wikipedia/S&P style ticker -> Yahoo Finance symbol (``BRK.B`` -> ``BRK-B``)."""
    return ticker.strip().upper().replace(".", "-")


def fetch_sp500_wikipedia(
    revision: int = WIKI_REVISION,
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    refresh: bool = False,
) -> str:
    """HTML of a pinned revision of the Wikipedia S&P 500 article (cached on disk)."""
    path = Path(cache_dir) / f"wiki_sp500_{revision}.html" if cache_dir is not None else None
    if path is not None and path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    url = f"https://en.wikipedia.org/w/index.php?title={WIKI_TITLE}&oldid={revision}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:  # fixed https URL
        html = str(resp.read().decode("utf-8"))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
    return html


def parse_sp500_tables(html: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(current, changes)`` with Yahoo-style symbols.

    ``current``: ``symbol, date_added``. ``changes``: ``date, added, removed``
    (either side may be missing, e.g. a spin-off add with no matching removal).
    """
    tables = pd.read_html(StringIO(html))
    current = changes = None
    for t in tables:
        cols = [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in t.columns]
        if "Symbol" in cols and "Date added" in cols:
            current = pd.DataFrame(
                {
                    "symbol": t["Symbol"].map(yahoo_symbol),
                    "date_added": pd.to_datetime(t["Date added"], errors="coerce"),
                }
            )
        elif any(c.startswith("Added") for c in cols) and any(
            c.startswith("Removed") for c in cols
        ):
            t.columns = cols
            add_col = next(c for c in cols if c.startswith("Added") and "Ticker" in c)
            rem_col = next(c for c in cols if c.startswith("Removed") and "Ticker" in c)
            changes = pd.DataFrame(
                {
                    "date": pd.to_datetime(t[cols[0]], format="mixed", errors="coerce"),
                    "added": t[add_col].map(_clean_symbol),
                    "removed": t[rem_col].map(_clean_symbol),
                }
            ).dropna(subset=["date"])
    if current is None or changes is None:
        raise ValueError("Could not find both the constituents and the changes table.")
    return current.reset_index(drop=True), changes.sort_values("date").reset_index(drop=True)


def _clean_symbol(v: object) -> str | None:
    if not isinstance(v, str) or not v.strip():
        return None
    return yahoo_symbol(re.sub(r"\[.*?\]", "", v))


def membership_matrix(
    current: pd.DataFrame,
    changes: pd.DataFrame,
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Boolean ``dates x tickers`` frame: was the ticker an index member on that date?

    Changes are effective at the open of their date. Starting from the current
    list, every change after ``d`` is undone to get membership on ``d``. A current
    member whose "date added" is after ``d`` is also excluded, unless the change
    log itself says it was a member then (it may have left and re-joined).
    """
    dates = pd.DatetimeIndex(dates).sort_values()
    members = set(current["symbol"])
    date_added = dict(zip(current["symbol"], current["date_added"]))
    logged: set[str] = set()  # names whose state at d is determined by the change log
    events = changes.sort_values("date", ascending=False).to_dict("records")
    i = 0
    rows: dict[pd.Timestamp, set[str]] = {}
    for d in dates[::-1]:
        while i < len(events) and events[i]["date"] > d:
            added, removed = events[i]["added"], events[i]["removed"]
            if isinstance(added, str):
                members.discard(added)
                logged.add(added)
            if isinstance(removed, str):
                members.add(removed)
                logged.add(removed)
            i += 1
        rows[d] = {
            t
            for t in members
            if t in logged or not (pd.notna(date_added.get(t)) and date_added[t] > d)
        }
    tickers = sorted(set().union(*rows.values())) if rows else []
    out = pd.DataFrame(False, index=dates, columns=tickers)
    for d, s in rows.items():
        out.loc[d, sorted(s)] = True
    return out


def membership_coverage(membership: pd.DataFrame, has_data: pd.DataFrame) -> pd.DataFrame:
    """Per date: reconstructed member count, members with price data, and the share missing."""
    n = membership.sum(axis=1)
    m = (membership & has_data.reindex_like(membership).fillna(False).astype(bool)).sum(axis=1)
    return pd.DataFrame({"members": n, "with_data": m, "missing_frac": 1.0 - m / n.where(n > 0)})


def sp500_membership(
    dates: pd.DatetimeIndex,
    revision: int = WIKI_REVISION,
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
) -> pd.DataFrame:
    """Convenience wrapper: fetch the pinned revision, parse it, build the matrix."""
    current, changes = parse_sp500_tables(fetch_sp500_wikipedia(revision, cache_dir))
    return membership_matrix(current, changes, dates)
