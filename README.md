# AMLB HW4 — Who Should Be in the Room

One 16-dimensional cosine space for the 197 stocks and 200 investors of HW4.

| File | What it is |
|---|---|
| `stocks.csv`, `managers.csv` | the submitted vector tables |
| `make_vectors.py` | reproduces both tables offline from the course `data/` folder and `external.parquet` |
| `external.parquet` | everything brought in from outside (SEC 13F holdings 2023Q3–2025Q4 filed by 2 Mar 2026, filer lists, market-wide 13F holder counts, 2024–25 IPO listing dates, SIC codes, prospectus cover facts, and `bge-base-en-v1.5` embeddings of business descriptions) — see the docstring of `make_vectors.py` |
| `design.md`, `answers.md` | write-up |

## Reproduce

Put the course's `data/` folder (companies.csv, filings.csv, holdings.csv, manager_info.csv) next to `make_vectors.py`, then

```
pip install numpy pandas pyarrow torch
python make_vectors.py            # --data data --external external.parquet --out .
python check_tables.py stocks.csv managers.csv   # the course's checker
```

Training is deterministic (float64, one CPU thread, seeds 0–9 rotated onto seed 0 and averaged) and takes about 25 minutes on one CPU core.
The `cover` table in `external.parquet` was tested in the backtests and is not used by the final model.
