"""Price data loading (Yahoo Finance or local CSV) with an on-disk cache."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

DEFAULT_CACHE_DIR = Path("data/cache")


def _tidy(px: pd.DataFrame, ffill_limit: int | None) -> pd.DataFrame:
    px = px.sort_index()
    px.index = pd.to_datetime(px.index)
    px.index.name = "Date"
    px.columns.name = None
    px = px.dropna(how="all")
    return px.ffill(limit=ffill_limit)


def load_yfinance_prices(
    tickers: list[str],
    start: str,
    end: str,
    field: str = "Adj Close",
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    ffill_limit: int | None = 5,
) -> pd.DataFrame:
    """Daily prices for ``tickers`` (columns in the order given).

    Downloads are cached as CSV under ``cache_dir`` keyed by tickers/dates/field so
    re-runs are fast and reproducible; pass ``cache_dir=None`` to disable or
    ``refresh=True`` to re-download. Short gaps are forward-filled (at most
    ``ffill_limit`` days). Tickers with a shorter history keep leading NaNs instead
    of silently truncating every other ticker's history; drop them explicitly with
    ``prices.dropna(axis=1)`` if you need a rectangular panel.
    """
    tickers = list(dict.fromkeys(tickers))
    cache_path: Path | None = None
    if cache_dir is not None:
        key = hashlib.sha1(f"{sorted(tickers)}|{start}|{end}|{field}".encode()).hexdigest()[:12]
        cache_path = Path(cache_dir) / f"yf_{key}.csv"
        if cache_path.exists() and not refresh:
            px = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            return _tidy(px[tickers], ffill_limit)

    import yfinance as yf

    df = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"yfinance returned no data for {tickers} ({start}..{end}).")
    if isinstance(df.columns, pd.MultiIndex):
        px = df[field].copy()
    else:  # single ticker, flat columns
        px = df[[field]].copy()
        px.columns = tickers
    missing = [t for t in tickers if t not in px.columns or px[t].isna().all()]
    if missing:
        raise RuntimeError(f"No '{field}' data returned for {missing}.")
    px = _tidy(px[tickers], ffill_limit)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        px.to_csv(cache_path)
    return px


@dataclass(frozen=True)
class PricePanel:
    """Daily OHLC-derived panel for a large universe, on one adjustment basis.

    ``close`` is the split- and dividend-adjusted close. ``open`` is the open scaled
    by the same day's adjustment factor (``Adj Close / Close``), so ``open / close``
    ratios are exact intraday returns and ``open[t] / close[t-1]`` is the overnight
    return including dividends. ``dollar_volume`` uses unadjusted prices.
    """

    close: pd.DataFrame
    open: pd.DataFrame
    dollar_volume: pd.DataFrame
    missing: tuple[str, ...] = field(default_factory=tuple)

    def returns(self) -> pd.DataFrame:
        return self.close.pct_change(fill_method=None)

    def share_volume(self) -> pd.DataFrame:
        """Share-volume proxy: dollar volume / adjusted close.

        Proportional to true share volume up to the dividend adjustment factor,
        which is constant between ex-dates, so ratios over short windows (as in
        :func:`sarb.strategy.pca_residual.volume_multiplier`) are exact apart from
        windows that span an ex-dividend date.
        """
        return self.dollar_volume / self.close


def load_yfinance_panel(
    tickers: list[str],
    start: str,
    end: str,
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    chunk_size: int = 100,
    ffill_limit: int | None = 5,
    retries: int = 2,
    retry_pause: float = 5.0,
) -> PricePanel:
    """Adjusted close/open and dollar volume for many tickers, downloaded in chunks.

    Unlike :func:`load_yfinance_prices` this does not raise on tickers without
    data (delisted names are expected in a point-in-time universe); they are
    returned in ``missing``. Cached as gzipped CSV, one file per field.
    """
    tickers = sorted(dict.fromkeys(tickers))
    key = hashlib.sha1(f"{tickers}|{start}|{end}|panel".encode()).hexdigest()[:12]
    fields = ("close", "open", "dollar_volume")
    paths = {f: Path(cache_dir) / f"panel_{key}_{f}.csv.gz" for f in fields} if cache_dir else {}
    if paths and all(p.exists() for p in paths.values()) and not refresh:
        frames = {
            f: pd.read_csv(p, index_col=0, parse_dates=True).astype(float) for f, p in paths.items()
        }
    else:
        import yfinance as yf

        parts: dict[str, list[pd.DataFrame]] = {f: [] for f in fields}
        todo, size = list(tickers), chunk_size
        # Yahoo intermittently returns "no data" for live tickers; retry those in
        # smaller chunks. Whatever is still empty after the retries is reported.
        for attempt in range(1 + retries):
            got: set[str] = set()
            for i in range(0, len(todo), size):
                chunk = todo[i : i + size]
                df = yf.download(
                    chunk, start=start, end=end, auto_adjust=False, progress=False, threads=True
                )
                if df is None or df.empty:
                    continue
                if not isinstance(df.columns, pd.MultiIndex):  # single ticker
                    df.columns = pd.MultiIndex.from_product([df.columns, chunk])
                ok = [t for t in chunk if t in df["Adj Close"] and df["Adj Close"][t].notna().any()]
                got.update(ok)
                factor = df["Adj Close"][ok] / df["Close"][ok]
                parts["close"].append(df["Adj Close"][ok])
                parts["open"].append(df["Open"][ok] * factor)
                parts["dollar_volume"].append(df["Close"][ok] * df["Volume"][ok])
            todo = [t for t in todo if t not in got]
            if not todo or attempt == retries:
                break
            time.sleep(retry_pause)
            size = max(1, size // 5)
        frames = {
            f: pd.concat(v, axis=1).reindex(columns=tickers) if v else pd.DataFrame(columns=tickers)
            for f, v in parts.items()
        }
        for f, p in paths.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            frames[f].to_csv(p, float_format="%.10g")
    close = _tidy(frames["close"], ffill_limit)
    have = [t for t in tickers if t in close.columns and close[t].notna().any()]
    missing = tuple(t for t in tickers if t not in have)
    idx = close.index
    open_ = frames["open"].reindex(index=idx, columns=have)
    open_.index.name = "Date"
    # A missing open (rare in Yahoo data) is treated as no overnight move.
    open_ = open_.where(open_.notna(), close[have].shift(1)).where(close[have].notna())
    return PricePanel(
        close=close[have],
        open=open_,
        dollar_volume=frames["dollar_volume"].reindex(index=idx, columns=have),
        missing=missing,
    )


def load_csv_prices(
    path_by_ticker: dict[str, str],
    date_col: str = "Date",
    price_col: str = "Adj Close",
) -> pd.DataFrame:
    """One CSV per ticker (e.g. Yahoo exports) -> aligned price panel without NaNs."""
    frames = []
    for tkr, path in path_by_ticker.items():
        df = pd.read_csv(path)
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).set_index(date_col)
        frames.append(df[[price_col]].rename(columns={price_col: tkr}))
    px = pd.concat(frames, axis=1).sort_index()
    return px.ffill().dropna()


def load_price_panel_csv(path: str | Path) -> pd.DataFrame:
    """A single wide CSV (``Date`` index, one column per ticker)."""
    return _tidy(pd.read_csv(path, index_col=0, parse_dates=True), ffill_limit=None)
