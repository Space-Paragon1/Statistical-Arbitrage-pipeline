"""Survivorship-free data from CRSP (via WRDS) in the pipeline's panel format.

Yahoo Finance drops companies once they delist, so a backtest on free data can't
hold the stocks that were acquired or failed, which is the bias the study
measures but can't remove (33% of 2010's S&P 500 members are missing). CRSP
keeps every security, including its delisting return. This module turns two
WRDS exports into the objects the PCA study already uses:

* the **daily stock file** (``crsp.dsf``, or the web query "Daily Stock File"):
  one row per security and day with ``PERMNO, date, PRC, RET, VOL`` and, if
  exported, ``OPENPRC``, ``TICKER``, and the delisting fields ``DLRET`` and
  ``DLSTDT``;
* **S&P 500 constituents** (``crsp.dsp500list``): ``PERMNO`` with membership
  ``start``/``ending`` dates (``MBRSTARTDT``/``MBRENDDT`` in the CIZ format).

Securities are identified by PERMNO (column labels are ``"P<permno>"``), which
unlike tickers never changes or gets reused.

Conventions
-----------
* ``close`` is a total-return index built from ``RET`` (where ``RET`` is a
  letter code or missing, the price change is used), starting at the first
  absolute price. A negative ``PRC`` is CRSP's bid/ask midpoint flag; its
  absolute value is used.
* ``open`` is on the same basis: ``close * OPENPRC / |PRC|``. A missing open is
  treated as no overnight move, as for Yahoo data.
* **Delisting.** ``DLRET`` is the return from the last price to what holders
  received. It is placed on the first trading day after the last price, as an
  overnight move (open = close on that day), after which the security has no
  prices. Positions held into that day earn it; the engine's
  ``on_missing="liquidate"`` then turns the holding into cash.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sarb.data.ingest import PricePanel


def _lower(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={c: str(c).strip().lower() for c in df.columns})


def _dates(s: pd.Series) -> pd.Series:
    """Parse ``YYYYMMDD`` (CRSP's integer dates) and ISO dates; blanks become NaT."""
    text = s.astype("string").str.strip()
    eight = text.str.fullmatch(r"\d{8}(\.0)?").fillna(False).astype(bool)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    if eight.any():
        out[eight] = pd.to_datetime(text[eight].str[:8], format="%Y%m%d")
    rest = ~eight & text.notna() & (text != "")
    if rest.any():
        out[rest] = pd.to_datetime(text[rest], format="mixed", errors="coerce")
    return out


def _numeric(raw: pd.DataFrame, col: str) -> pd.Series:
    """Numeric column, or all-NaN when the export doesn't have it."""
    if col not in raw.columns:
        return pd.Series(np.nan, index=raw.index)
    return pd.to_numeric(raw[col], errors="coerce")


def _label(permno: object) -> str:
    return f"P{int(float(str(permno)))}"


def load_crsp_daily(
    path: str | Path | pd.DataFrame,
    start: str | None = None,
    end: str | None = None,
) -> tuple[PricePanel, dict[str, str]]:
    """Read a CRSP daily stock file into a :class:`PricePanel` keyed by PERMNO.

    Returns the panel and a map from column label to the last ticker seen (for
    display; empty if the export has no ``TICKER`` column).
    """
    raw = _lower(path.copy() if isinstance(path, pd.DataFrame) else pd.read_csv(path, dtype=str))
    for col in ("permno", "date", "prc", "ret", "vol"):
        if col not in raw.columns:
            raise ValueError(f"CRSP daily file is missing the {col.upper()} column")
    df = pd.DataFrame(
        {
            "id": raw["permno"].map(_label),
            "date": _dates(raw["date"]),
            "prc": pd.to_numeric(raw["prc"], errors="coerce").abs().replace(0.0, np.nan),
            "ret": pd.to_numeric(raw["ret"], errors="coerce"),
            "vol": pd.to_numeric(raw["vol"], errors="coerce"),
            "openprc": _numeric(raw, "openprc"),
            "dlret": _numeric(raw, "dlret"),
        }
    ).dropna(subset=["date"])
    if start is not None:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["date"] <= pd.Timestamp(end)]
    calendar = pd.DatetimeIndex(sorted(df["date"].unique()), name="Date")
    df = df.sort_values(["id", "date"]).drop_duplicates(["id", "date"], keep="last")
    tickers: dict[str, str] = {}
    if "ticker" in raw.columns:
        t = raw.loc[df.index, "ticker"].fillna("")
        tickers = {k: v for k, v in zip(df["id"], t) if v}  # rows are date-sorted: last wins
    pivot = {
        c: df.pivot(index="date", columns="id", values=c).reindex(calendar)
        for c in ("prc", "ret", "vol", "openprc", "dlret")
    }
    prc, ret, vol = pivot["prc"], pivot["ret"], pivot["vol"]

    # Total return, falling back to the price change where RET is missing.
    price_ret = prc / prc.ffill().shift(1) - 1.0
    r = ret.where(ret.notna(), price_ret)
    have = prc.notna()
    first = have.idxmax()  # first date with a price, per security
    close = pd.DataFrame(np.nan, index=calendar, columns=prc.columns)
    for c in prc.columns:
        live = have[c]
        if not live.any():
            continue
        idx = live[live].index
        growth = (1.0 + r[c].loc[idx].fillna(0.0)).to_numpy(copy=True)
        growth[0] = 1.0
        close.loc[idx, c] = prc.at[first[c], c] * np.cumprod(growth)

    open_ = close * (pivot["openprc"] / prc)
    dollar_volume = prc * vol

    # Delisting returns: one more (overnight) bar after the last price.
    dl = pivot["dlret"]
    for c in dl.columns[dl.notna().any()]:
        last = close[c].last_valid_index()
        pos = calendar.get_loc(last) + 1 if last is not None else len(calendar)
        if pos >= len(calendar):
            continue  # delisted after the sample ends
        value = float(dl[c].dropna().iloc[-1])
        nxt = calendar[pos]
        close.loc[nxt:, c] = np.nan
        close.at[nxt, c] = close.at[last, c] * (1.0 + value)
        open_.loc[nxt:, c] = np.nan
        open_.at[nxt, c] = close.at[nxt, c]
        dollar_volume.loc[nxt:, c] = np.nan

    # A missing open is treated as no overnight move (as for Yahoo data).
    open_ = open_.where(open_.notna(), close.shift(1)).where(close.notna())
    close.index.name = open_.index.name = dollar_volume.index.name = "Date"
    keep = close.columns[close.notna().any()]
    return (
        PricePanel(close=close[keep], open=open_[keep], dollar_volume=dollar_volume[keep]),
        tickers,
    )


def load_crsp_sp500(path: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Membership spells ``label, start, end`` from ``dsp500list`` (either format)."""
    raw = _lower(path.copy() if isinstance(path, pd.DataFrame) else pd.read_csv(path, dtype=str))
    pairs = [("start", "ending"), ("mbrstartdt", "mbrenddt"), ("from", "thru")]
    for a, b in pairs:
        if a in raw.columns and b in raw.columns:
            break
    else:
        raise ValueError("membership file needs start/ending (or mbrstartdt/mbrenddt) columns")
    if "permno" not in raw.columns:
        raise ValueError("membership file is missing the PERMNO column")
    end = _dates(raw[b]).fillna(pd.Timestamp("2262-01-01"))
    return pd.DataFrame(
        {"label": raw["permno"].map(_label), "start": _dates(raw[a]), "end": end}
    ).dropna(subset=["start"])


def crsp_membership(spells: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Boolean ``dates x label`` frame: member on that date (start and end inclusive)."""
    dates = pd.DatetimeIndex(dates)
    out = pd.DataFrame(False, index=dates, columns=sorted(spells["label"].unique()))
    for label, a, b in zip(spells["label"], spells["start"], spells["end"]):
        out.loc[(dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b)), label] = True
    return out
