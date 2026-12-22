# Owner actions

Everything in the roadmap that code can do is done. These remaining steps need an account, credentials or a licence that only the repository owner can provide. Each is optional: the project is complete without them.

## 1. Run the PCA study on survivorship-free data (roadmap 3.6)

Yahoo has no history for a third of 2010's S&P 500 members, so the study can't trade companies that were later acquired or failed. CRSP keeps them, including their delisting returns, and the pipeline already loads it.

1. Get WRDS access (usually through a university library).
2. Export from WRDS, as CSV:
   * **CRSP daily stock file** (`crsp.dsf`), 1999–2025, with `PERMNO, date, PRC, RET, VOL`, and if available `OPENPRC, TICKER, DLRET, DLSTDT`.
   * **CRSP S&P 500 constituents** (`crsp.dsp500list`): `PERMNO` with membership start and end dates.
3. Run the headline and the protocol's selected candidate on it, logging the trials:
   ```bash
   sarb pca --crsp-daily dsf.csv.gz --crsp-sp500 dsp500list.csv \
            --variants paper_k15 var55_entry_volume_band05 \
            --registry docs/trials.csv --label crsp --out docs/figures
   ```
4. Report it in the research note as a **robustness check of the existing conclusion**, not a new selection: the protocol's choice was made on Yahoo data and stays fixed. Note the data fingerprint, which `trials.csv` records.

## 2. Move scheduled paper trading to Alpaca (roadmap 4.6)

The schedule is already on, with the free `sim` broker: it has run every trading evening since 4 December 2026 (roadmap 6.1), and the record is on the `paper-trading-state` branch under `sim/`. Moving it to a real broker's paper account needs keys:

1. Create an Alpaca account and generate **paper** API keys. If the paper account lets you set the starting balance, use $1M ([why](live_trading.md#alpaca-paper-account)).
2. In **Settings → Secrets and variables → Actions**:
   * secrets `ALPACA_API_KEY_ID` and `ALPACA_API_SECRET_KEY`;
   * variable `PAPER_TRADING_BROKER` = `alpaca`.
3. Start it once by hand: **Actions → Paper trading → Run workflow**, broker `alpaca`. Check the job summary, and that the state branch now has an `alpaca/` directory. The scheduled runs then use Alpaca; the `sim` record stops but stays on the branch.
4. To pause, set the variable `SARB_KILL_SWITCH` to `1` (runs are recorded as blocked) or `PAPER_TRADING_ENABLED` to `false` (runs don't start).

After about 20 runs, `sarb live report` on the state branch gives the paper account's tracking error against the backtest. Writing that up is roadmap 6.3.

## 3. Optional: publish the package to PyPI

The release workflow already builds and checks the wheel and sdist for every `v*` tag. To also publish them:

1. Check the name `stat-arb-research-pipeline` is free on PyPI, or choose another in `pyproject.toml`.
2. On PyPI, add a **trusted publisher** for this repository, workflow `release.yml`, environment `pypi`.
3. Add this job to [`.github/workflows/release.yml`](../.github/workflows/release.yml):
   ```yaml
     pypi:
       needs: release
       runs-on: ubuntu-latest
       environment: pypi
       permissions:
         id-token: write
       steps:
         - uses: actions/download-artifact@v4
           with:
             name: dist
             path: dist
         - uses: pypa/gh-action-pypi-publish@release/v1
   ```

## 4. Optional: GitHub Pages

To serve the research note and the submission page as web pages: **Settings → Pages → Deploy from a branch → `main` / root**. The submission page is then at `https://<owner>.github.io/Statistical-Arbitrage-pipeline/bridgewater_submission.html`. Only do this if you want the submission page public.

## 5. Host the dashboard

Done on 2026-12-21: [live dashboard](https://statistical-arbitrage-pipeline-k6cxnquzk7zsbztl7dd8cy.streamlit.app/). The steps, for a redeploy or a fork:

[Streamlit Community Cloud](https://share.streamlit.io) runs `app/streamlit_app.py` from this repository and gives it a public link.

1. Sign in with the GitHub account that owns the repository.
2. **Create app → Deploy a public app from GitHub**: this repository, branch `main`, main file `app/streamlit_app.py`.
3. Under **Advanced settings**, choose Python 3.12. No secrets are needed.
4. Add the link to the README and to the repository's **About** box.

Every push to `main` redeploys it. An app that nobody opens goes to sleep, so open the link a few minutes before showing it to someone.
