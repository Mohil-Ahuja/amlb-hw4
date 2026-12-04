# Design: one cosine space for stocks and investors

## Data and cutoffs
The decision date is 2 March 2026. I extended the supplied holdings with the SEC Form 13F bulk data sets: every 13F the 200 investors filed **by 2 March 2026**, for quarter-ends from September 2023 to December 2025. That covers about 5,200 issuers (merged by CUSIP-6) and agrees with `holdings.csv` on 99.9% of rows; the supplied file wins where they overlap. The same filings count each issuer's market-wide holders.

I linked 373 companies that listed in 2024–25 (EDGAR 424B4 index, name-matched to new CUSIPs) and recorded which of the 200 held each at its first quarter-end. SIC codes come only from dated sources: the header of the filing used, or SEC Financial Statement Data Sets filed before the cutoff.

For text, I took the business description from:
- the last 10-K before the cutoff ("Item 1") for established stocks;
- the last full registration statement **before the IPO** ("Overview") for every listing.

These were embedded locally with `bge-base-en-v1.5` (pinned revision); no model was asked about any company. Everything external is in `external.parquet`.

## The space
Investor m has a free vector U_m. Stock s has V_s = Φ_s·W + Ψ_s·W₂ + E_s:
- **Φ:** SIC division, 2-digit and 3-digit indicators, an 8-dimensional whitened PCA of the text embedding, and a constant.
- **Ψ (traded stocks):** holders among the 200 and their 1- and 2-quarter changes, market-wide holders and their change, and time since listing.
- **E:** a free residual for stocks with history, ridge-penalised towards Φ·W.

A 2026 listing gets Φ·W. W is trained on 2024–25 listings in exactly that cold form. The PCA and SIC vocabularies are fitted only on documents public by the cutoff.

## Objective
Three logistic losses on a·cos(U_m, V_s), trained jointly; intercepts absorb what a test does not reward and never enter the output.
- **A (portfolio):** held or not, filers × traded stocks, last four quarter-ends; stock and investor intercepts, so it learns tastes, not breadth or popularity.
- **B (new listings):** each past IPO, held or not at its first quarter-end, via its cold vector; only a listing intercept, so appetite for new issues must live in the cosine (Test 1).
- **C (new buys):** stocks not held at quarter q, labelled by holding at q+2; only an investor intercept (mirrors Test 3).

Missing holdings are negatives, weighted like positives. Loss weights are 1, 1 and 3; ridge is 0.3 on E and 30 on the text weights. Training uses Adam for 800 steps, in float64 on one thread with a fixed seed, so `make_vectors.py` reproduces the tables exactly.

## Testing
I re-implemented the tests and replayed the pipeline at six quarterly decision dates (June 2024 – September 2025), each refit using only data public then, PCA included. Each date is scored on:
- the following three months' listings (61 in total);
- new buys two quarters ahead among the 100 most widely held stocks plus recent listings.

Choices used the mean over six dates and three seeds.

| Six-date mean | Test 1 | Test 2 | Test 3 |
|---|---|---|---|
| Investors ranked by past IPO-buying rate, one stock vector | 0.867 | 0.500 | 0.500 |
| Model without text | 0.893 | 0.708 | 0.637 |
| **Final model** | **0.894** | **0.736** | **0.634** |

Findings:
- Objective C lifted Test 3 from about 0.59 to 0.64.
- Ψ helped Test 3 slightly.
- Prospectus cover facts (exchange tier, deal size) overfitted and were dropped.
- Unregularised text raised Test 2 but cost Test 1; with a heavy ridge, text adds about 0.03 to Test 2 at no cost to Test 1.

## Why 16 dimensions
Holdings are not low-rank: in December 2025, 16 components explain only 35% of the variance of 200 investors × 2,096 stocks. The tests need only a few directions:
- one for appetite for new issues (a single number per investor scores 0.87 on Test 1);
- several for sector, size and style (Test 2);
- some for popularity and momentum (Test 3).

Refitting the final model at other widths gave mean scores of:

| Dimensions | 4 | 8 | **16** | 32 |
|---|---|---|---|---|
| Mean score | 0.723 | 0.741 | **0.754** | 0.747 |

With fewer than 16, tastes blur (Test 2 falls to 0.67 at 4). With more, the extra freedom overfits the scarce listing events (131 with a holder before the cutoff).

## Limits
Test 1 listings are thinly held (mostly 3–6 holders among the 200), so backtest AUCs move about ±0.03 between dates. 13F shows only long quarter-end positions. About 9% of positions are in issuers without a linked SIC code.
