"""HW4: one 16-dimensional cosine space for 197 stocks and 200 investors.

Reproduces stocks.csv and managers.csv offline from data/*.csv and external.parquet:
    python make_vectors.py [--data data] [--external external.parquet] [--out .]

Decision date: 2 March 2026. Every holding used was reported in a 13F filed by that date; each 2026 listing is
described only by its own registration statement filed before its IPO, and every transformation (PCA of text
embeddings, SIC vocabularies) is fitted on documents public by 2 March 2026.

Model (CPU, float64, seeds 0-9; the ten fits are rotated onto seed 0 and averaged):
    investor m: free vector U_m.          stock s: V_s = Phi_s W + Psi_s W2 + E_s     (2026 listings: V_s = Phi_s W)
    Phi = SIC hierarchy (division / 2- / 3-digit) + PCA of the business-description embedding (+ constant)
    Psi = time-varying descriptors of traded stocks (holders among the 200 and market-wide, their changes, age since listing)
    E   = free residual for stocks with a holdings history (ridge-penalised towards Phi W)
    Three weighted logistic objectives on a*cos(U_m, V_s), with nuisance intercepts that never enter the output:
      A portfolio:    held(m,s) at the latest four quarter-ends   + stock and investor intercepts
      B new listings: held(m,e) at the first quarter-end after each 2024-25 IPO, using the IPO's cold vector Phi_e W
                      + listing intercept only, so investors' appetite for new issues must live in the cosine
      C new buys:     held at q+2 among stocks not held at q      + investor intercept only
"""
import argparse, pathlib, numpy as np, pandas as pd, torch

CONFIG = dict(dim=16, use_text=True, text_model="bge", text_dim=8, sic_min=3, nA=4, n_hist=4, n_trans=3,
              wA=1.0, wB=1.0, wC=3.0, pos_weight=1.0, alpha=8.0, lr=0.03, iters=800,
              lU=1e-3, lW=1e-3, lWt=30.0, lE=0.3, seeds=list(range(10)))
D = pd.Timestamp("2026-03-02")
QE = pd.to_datetime(["2023-09-30", "2023-12-31", "2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31",
                     "2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"])


def add_q(q, k):
    return (pd.Timestamp(q) + pd.offsets.QuarterEnd(k)).normalize()


def first_qe(d):
    m = QE >= pd.Timestamp(d)
    return QE[m].min() if m.any() else pd.NaT


# ---------------------------------------------------------------- data
def load(data, external):
    data = pathlib.Path(data)
    c = pd.read_csv(data / "companies.csv"); m = pd.read_csv(data / "manager_info.csv")
    h = pd.read_csv(data / "holdings.csv", parse_dates=["quarter_end", "filing_date"])
    f = pd.read_csv(data / "filings.csv", parse_dates=["quarter_end", "filing_date"])
    X = pd.read_parquet(external)
    T = {t: g.reset_index(drop=True) for t, g in X.groupby("table")}
    hold = T["hold"]
    H = pd.concat([
        pd.DataFrame({"manager_id": hold.manager_id.astype(str), "PERIOD": pd.to_datetime(hold.period), "key": hold.key.astype(str), "value": hold.value}),
        pd.DataFrame({"manager_id": h.manager_id, "PERIOD": h.quarter_end, "key": h.stock_id, "value": h.value_usd.astype(float)})])
    H = H[(H.value > 0) & (H.PERIOD >= "2023-09-30")].reset_index(drop=True)
    fl = T["filer"]
    F = pd.concat([pd.DataFrame({"manager_id": fl.manager_id.astype(str), "PERIOD": pd.to_datetime(fl.period)}),
                   f[f.filing_date <= D].rename(columns={"quarter_end": "PERIOD"})[["manager_id", "PERIOD"]]]).drop_duplicates()
    F = F[F.PERIOD >= "2023-09-30"]
    G = pd.DataFrame({"PERIOD": pd.to_datetime(T["gpop"].period), "key": T["gpop"].key.astype(str), "n_all": T["gpop"].value})
    own = c[c.status != "established"]
    ev = pd.concat([pd.DataFrame({"key": own.stock_id, "listing_date": pd.to_datetime(own.listing_date)}),
                    pd.DataFrame({"key": T["event"].key.astype(str), "listing_date": pd.to_datetime(T["event"].date)})]).drop_duplicates("key").reset_index(drop=True)
    st = T["stock"]
    meta = pd.DataFrame({"key": st.key.astype(str), "sic": st.text.astype(str), "doc_key": st.period.astype("object")}).set_index("key")
    meta["doc_key"] = meta.doc_key.where(meta.doc_key.notna(), None)
    emb = {}
    name = "emb_" + CONFIG["text_model"]
    if name in T:
        emb = {k: np.asarray(v, np.float32) for k, v in zip(T[name].key.astype(str), T[name].vec)}
    return dict(c=c, m=m, H=H, F=F, G=G, ev=ev, meta=meta, emb=emb)


# ---------------------------------------------------------------- features
def sic_division(s):
    try:
        x = int(s)
    except Exception:
        return "FUND" if s == "FUND" else "NA"
    if x == 6770:
        return "SPAC"
    for lo, hi, d in [(100, 999, "A"), (1000, 1499, "B"), (1500, 1799, "C"), (2000, 3999, "D"), (4000, 4999, "E"),
                      (5000, 5199, "F"), (5200, 5999, "G"), (6000, 6799, "H"), (7000, 8999, "I"), (9100, 9999, "J")]:
        if lo <= x <= hi:
            return d
    return "NA"


def build_phi(W, keys, fit_keys, cfg):
    meta = W["meta"]
    sic = [meta.sic.get(k, "NA") if k in meta.index else "NA" for k in keys]
    fit_sic = [meta.sic.get(k, "NA") if k in meta.index else "NA" for k in fit_keys]
    blocks, cols = [], []
    for lvl, fn in [("div", sic_division), ("s2", lambda s: s[:2] if s not in ("NA", "FUND") else s),
                    ("s3", lambda s: s[:3] if s not in ("NA", "FUND") else s)]:
        vf = pd.Series([fn(s) for s in fit_sic]).value_counts()
        vocab = [v for v, n in vf.items() if n >= cfg["sic_min"] and v != "NA"]
        idx = {v: i for i, v in enumerate(vocab)}
        X = np.zeros((len(keys), len(vocab)), np.float32)
        for i, s in enumerate(sic):
            j = idx.get(fn(s))
            if j is not None:
                X[i, j] = 1.0
        blocks.append(X); cols += [f"{lvl}:{v}" for v in vocab]
    if cfg["use_text"]:
        E0, dk = W["emb"], meta.doc_key.to_dict()
        E = {k: E0[dk[k]] for k in set(keys) | set(fit_keys) if k in dk and isinstance(dk[k], str) and dk[k] in E0}
        fit = np.array([E[k] for k in fit_keys if k in E])
        mu = fit.mean(0)
        _, S, Vt = np.linalg.svd(fit - mu, full_matrices=False)
        td = cfg["text_dim"]
        P = Vt[:td].T / (S[:td] / np.sqrt(len(fit)))
        X = np.zeros((len(keys), td), np.float32); has = np.zeros((len(keys), 1), np.float32)
        for i, k in enumerate(keys):
            if k in E:
                X[i] = (E[k] - mu) @ P; has[i] = 1
        X = np.clip(X, -4, 4) / np.sqrt(td)
        blocks += [X, has]; cols += [f"t{i}" for i in range(td)] + ["has_text"]
    blocks.append(np.ones((len(keys), 1), np.float32)); cols.append("const")
    return np.concatenate(blocks, 1).astype(np.float32), cols


def psi(keys, q, H, G, ev):
    ki = {k: i for i, k in enumerate(keys)}
    def count(df, qq, col):
        x = np.zeros(len(keys))
        s = df[df.PERIOD == qq]
        s = s.groupby("key").manager_id.nunique() if col is None else s.set_index("key")[col]
        for k, v in s.items():
            if k in ki:
                x[ki[k]] = v
        return x
    a0, a1, a2 = count(H, q, None), count(H, add_q(q, -1), None), count(H, add_q(q, -2), None)
    g0, g1 = count(G, q, "n_all"), count(G, add_q(q, -1), "n_all")
    l0, l1, l2, lg0, lg1 = np.log1p(a0), np.log1p(a1), np.log1p(a2), np.log1p(g0), np.log1p(g1)
    age = np.full(len(keys), 99.0)
    for k, d in zip(ev.key, ev.listing_date):
        if k in ki and pd.notna(d) and d <= q:
            age[ki[k]] = (q - d).days / 30.4
    cols = [l0 / 3, (l0 - l1), (l0 - l2), lg0 / 6, (lg0 - lg1),
            (age <= 6).astype(float), ((age > 6) & (age <= 12)).astype(float), ((age > 12) & (age <= 24)).astype(float)]
    return np.stack(cols, 1).astype(np.float32)


# ---------------------------------------------------------------- training data at the decision date
def held_sets(H, q):
    return H[H.PERIOD == q].groupby("manager_id").key.agg(set).to_dict()


def filer_list(F, q):
    return sorted(F[F.PERIOD == q].manager_id)


def prepare(W, cfg):
    H, F, G, ev, c = W["H"], W["F"], W["G"], W["ev"].copy(), W["c"]
    nf = F.groupby("PERIOD").size(); qs = sorted(nf[nf >= 150].index); Qs = qs[-1]
    mids = list(W["m"].manager_id); mi = {m: i for i, m in enumerate(mids)}
    ev["fq"] = ev.listing_date.map(first_qe)
    tr_ev = ev[(ev.listing_date < D) & ev.fq.isin(qs)]
    warm = set(H[H.PERIOD.isin(qs[-cfg["n_hist"]:])].key)
    own_listed = c[(c.status == "ipo_2025H2") & (pd.to_datetime(c.listing_date) < D)].stock_id
    warm = sorted(warm | set(own_listed) | set(c[c.status == "established"].stock_id) | set(ev[ev.listing_date < D].key))
    trans = [(qs[i], qs[i + 2]) for i in range(len(qs) - 2) if add_q(qs[i], 2) == qs[i + 2]][-cfg["n_trans"]:]
    cold = list(tr_ev.key) + list(c[c.status == "ipo_2026"].stock_id)
    keys = list(dict.fromkeys(warm + cold)); ki = {k: i for i, k in enumerate(keys)}
    Phi, cols = build_phi(W, keys, warm + list(tr_ev.key), cfg)
    nM, nS = len(mids), len(keys)
    cache = {}
    def ps(q):
        if q not in cache:
            cache[q] = psi(keys, q, H, G, W["ev"])
        return cache[q]
    wk = np.array([ki[k] for k in warm])
    A = []
    for q in qs[-cfg["nA"]:]:
        Y = np.zeros((nM, nS), np.float32); Mk = np.zeros((nM, nS), np.float32)
        Mk[np.ix_([mi[m] for m in filer_list(F, q) if m in mi], wk)] = 1
        h = H[(H.PERIOD == q) & H.key.isin(ki)]
        Y[h.manager_id.map(mi).values, h.key.map(ki).values] = 1
        A.append((Y, Mk, ps(q)))
    Bev = []
    for _, e in tr_ev.iterrows():
        fl = [mi[m] for m in filer_list(F, e.fq) if m in mi]
        hs = set(H[(H.PERIOD == e.fq) & (H.key == e.key)].manager_id)
        y = np.array([mids[i] in hs for i in fl], np.float32)
        if y.sum() >= 1:
            Bev.append((ki[e.key], np.array(fl), y))
    C = []
    for qb, qt in trans:
        hb, ht = held_sets(H, qb), held_sets(H, qt)
        fl = set(filer_list(F, qb)) & set(filer_list(F, qt))
        uidx = np.array([ki[k] for k in set(H[H.PERIOD == qb].key) & set(ki)])
        Y = np.zeros((nM, nS), np.float32); Mk = np.zeros((nM, nS), np.float32)
        for m in fl:
            i = mi[m]; Mk[i, uidx] = 1
            for k in hb.get(m, ()):
                if k in ki: Mk[i, ki[k]] = 0
            for k in ht.get(m, set()) - hb.get(m, set()):
                if k in ki: Y[i, ki[k]] = 1
        C.append((Y * Mk, Mk, ps(qb)))
    warm_mask = np.zeros(nS, np.float32); warm_mask[wk] = 1
    return dict(keys=keys, ki=ki, mids=mids, Phi=Phi, cols=cols, A=A, B=Bev, C=C, warm_mask=warm_mask, psi_out=ps(Qs))


# ---------------------------------------------------------------- model
def train(P, cfg, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    dt = torch.float64
    T = lambda a: torch.tensor(np.asarray(a), dtype=dt)
    d = cfg["dim"]; Phi = T(P["Phi"]); nM, nS, nF = len(P["mids"]), Phi.shape[0], Phi.shape[1]; nP = P["psi_out"].shape[1]
    U = torch.nn.Parameter(0.1 * torch.randn(nM, d, dtype=dt))
    Wt = torch.nn.Parameter(0.1 * torch.randn(nF, d, dtype=dt))
    W2 = torch.nn.Parameter(0.01 * torch.randn(max(nP, 1), d, dtype=dt))
    E = torch.nn.Parameter(torch.zeros(nS, d, dtype=dt))
    bA = torch.nn.Parameter(torch.zeros(len(P["A"]), nS, dtype=dt) - 3); cA = torch.nn.Parameter(torch.zeros(len(P["A"]), nM, dtype=dt))
    bB = torch.nn.Parameter(torch.zeros(nS, dtype=dt) - 3); cC = torch.nn.Parameter(torch.zeros(len(P["C"]), nM, dtype=dt) - 4)
    la = torch.nn.Parameter(torch.tensor(np.log(cfg["alpha"]), dtype=dt))
    opt = torch.optim.Adam([U, Wt, W2, E, bA, cA, bB, cC, la], lr=cfg["lr"])
    wm = T(P["warm_mask"])[:, None]
    tmask = T([[1.0] if (c.startswith("t") and c[1:].isdigit()) or c == "has_text" else [0.0] for c in P["cols"]])
    A = [(T(Y), T(M), T(S)) for Y, M, S in P["A"]]; C = [(T(Y), T(M), T(S)) for Y, M, S in P["C"]]
    Bs = torch.tensor([s for s, _, _ in P["B"]], dtype=torch.long)
    Bf = torch.cat([torch.tensor(f, dtype=torch.long) for _, f, _ in P["B"]])
    Be = torch.cat([torch.full((len(f),), e) for e, (_, f, _) in enumerate(P["B"])])
    By = torch.cat([T(y) for _, _, y in P["B"]])
    bce = torch.nn.functional.binary_cross_entropy_with_logits; nrm = torch.nn.functional.normalize
    pw = torch.tensor(cfg["pos_weight"], dtype=dt)
    def Vw(S):
        return Phi @ Wt + E * wm + (S @ W2) * wm
    for it in range(cfg["iters"]):
        opt.zero_grad()
        a = la.exp(); Un = nrm(U, dim=1); loss = 0.0
        for j, (Y, M, S) in enumerate(A):
            lg = a * (Un @ nrm(Vw(S), dim=1).T) + bA[j][None, :] + cA[j][:, None]
            loss = loss + cfg["wA"] * (bce(lg, Y, reduction="none", pos_weight=pw) * M).sum() / M.sum() / len(A)
        Cc = Un @ nrm((Phi @ Wt)[Bs], dim=1).T
        loss = loss + cfg["wB"] * bce(a * Cc[Bf, Be] + bB[Bs][Be], By, pos_weight=pw)
        for j, (Y, M, S) in enumerate(C):
            lg = a * (Un @ nrm(Vw(S), dim=1).T) + cC[j][:, None]
            loss = loss + cfg["wC"] * (bce(lg, Y, reduction="none", pos_weight=pw) * M).sum() / M.sum() / len(C)
        reg = cfg["lU"] * (U ** 2).sum(1).mean() + cfg["lW"] * (Wt ** 2).sum() + cfg["lE"] * ((E * wm) ** 2).sum(1).mean() \
            + cfg["lW"] * (W2 ** 2).sum() + cfg["lWt"] * ((Wt * tmask) ** 2).sum()
        (loss + reg).backward(); opt.step()
    with torch.no_grad():
        return U.numpy().copy(), (Phi @ Wt).numpy().copy(), Vw(T(P["psi_out"])).numpy().copy()


def procrustes_mean(Us, Vs):
    """Seed ensemble kept at 16 dimensions: unit-normalise each fit's investor and stock rows, rotate the fit
    (one orthogonal matrix for both towers, so its cosines are unchanged) onto seed 0, and average."""
    unit = lambda X: X / np.linalg.norm(X, axis=1, keepdims=True)
    X0 = np.r_[unit(Us[0]), unit(Vs[0])]; Ua = np.zeros_like(Us[0]); Va = np.zeros_like(Vs[0])
    for U, V in zip(Us, Vs):
        a, _, b = np.linalg.svd(np.r_[unit(U), unit(V)].T @ X0); R = a @ b
        Ua += unit(U) @ R; Va += unit(V) @ R
    return Ua / len(Us), Va / len(Vs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--external", default="external.parquet"); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    W = load(a.data, a.external)
    P = prepare(W, CONFIG)
    fits = [train(P, CONFIG, s) for s in CONFIG["seeds"]]
    new = [P["ki"][s] for s in W["c"].stock_id[W["c"].status == "ipo_2026"]]
    assert all(np.allclose(f[1][new], f[2][new]) for f in fits)   # a 2026 listing's vector is its cold vector Phi W
    U, Vw = procrustes_mean([f[0] for f in fits], [f[2] for f in fits]); Vc = Vw   # cold rows of Vw equal Phi W
    ki = P["ki"]; c = W["c"]; cols = [f"d{i}" for i in range(1, 17)]
    S = pd.DataFrame([[s] + list(Vc[ki[s]] if st == "ipo_2026" else Vw[ki[s]]) for s, st in zip(c.stock_id, c.status)], columns=["stock_id"] + cols)
    M = pd.DataFrame(U, columns=cols); M.insert(0, "manager_id", P["mids"])
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S.to_csv(out / "stocks.csv", index=False, float_format="%.10f"); M.to_csv(out / "managers.csv", index=False, float_format="%.10f")
    print(f"wrote {len(S)} stocks and {len(M)} managers to {out}")


if __name__ == "__main__":
    main()
