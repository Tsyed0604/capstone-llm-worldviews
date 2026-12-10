"""
Capstone: Do LLM Worldviews Match Human Ones?
Compares the LLM filter bubble model (Lorenz & Gunes) with World Values Survey data.

Usage:
    python analysis.py                      # LLM part only (no WVS file needed)
    python analysis.py path/to/WVS7.csv     # LLM part + WVS comparison

Inputs (in ./data):
    wvs_statements_sheet.csv  - the 100 statements, WVS codes, answer scales,
                                progressive/conservative label and WVS_PC1
                                (public sheet from the authors)
    runs/*.json               - final state of the 122 published model runs
    runs_manifest.json        - run settings (memory M, openmindedness, posting)

Outputs go to ./output
"""

import glob
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 9})


def log(*a):
    print(*a)
    with open(OUT / "results.txt", "a", encoding="utf-8") as f:
        print(*a, file=f)


# ---------------------------------------------------------------- statements
def load_statements() -> pd.DataFrame:
    s = pd.read_csv(DATA / "wvs_statements_sheet.csv", encoding="utf-8")
    s = s[s["Selection_ABMLLM"] == 1].copy()
    s["Worldview_Statement"] = (s["Worldview_Statement"].astype(str)
                                .str.replace("�", "'").str.replace("\n", " ").str.strip())
    s["same_question"] = s["Question_ID"]
    return s.set_index("S_id")


# ---------------------------------------------------------------- LLM runs
def load_runs(stmts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (agent x statement 0/1 matrix, agent info)."""
    manifest = {Path(m["file"]).name: m for m in json.load(open(DATA / "runs_manifest.json"))}
    rows, info = [], []
    for f in sorted(glob.glob(str(DATA / "runs" / "*.json"))):
        meta = manifest[Path(f).name]
        d = json.load(open(f, encoding="utf-8"))
        held = {}
        for l in d["links"]:
            if l["type"] == "AS":
                held.setdefault(l["source"], set()).add(l["target"])
        for agent, ss in held.items():
            rows.append({s: 1 for s in ss})
            info.append({"run": Path(f).stem, "agent": agent, "M": meta["M"],
                         "openmindedness": meta["openmindedness"], "post": meta["post"],
                         "N": meta["N"]})
    X = pd.DataFrame(rows).reindex(columns=stmts.index).fillna(0).astype(int)
    unknown = set().union(*[set(r) for r in rows]) - set(stmts.index)
    if unknown:
        log(f"Note: {len(unknown)} statement ids in runs not in sheet: {sorted(unknown)[:5]}")
    return X, pd.DataFrame(info)


# ---------------------------------------------------------------- WVS
def load_wvs(path: str, stmts: pd.DataFrame) -> pd.DataFrame:
    """Respondent x statement approval in [0, 1] using the sheet's scales."""
    with open(path, encoding="utf-8", errors="replace") as f:
        head = f.readline()
    sep = ";" if head.count(";") > head.count(",") else ","
    header = [h.strip().strip('"') for h in head.strip().split(sep)]
    lower = {h.lower(): h for h in header}
    qcols = {q: lower.get(q.lower()) for q in stmts["Question_ID"].unique()}
    missing = [q for q, c in qcols.items() if c is None]
    if missing:
        log(f"WARNING: WVS file has no column for {missing}")
    country = next((lower[c] for c in ["b_country_alpha", "b_country", "country"] if c in lower), None)
    use = [c for c in qcols.values() if c] + ([country] if country else [])
    raw = pd.read_csv(path, sep=sep, usecols=use, low_memory=False)

    A = pd.DataFrame(index=raw.index)
    for sid, r in stmts.iterrows():
        col = qcols.get(r["Question_ID"])
        if not col:
            continue
        x = pd.to_numeric(raw[col], errors="coerce")
        x = x.where(x >= 0)  # negative codes = don't know / no answer / not asked
        mx, mn, mid = r["max_approval"], r["min_approval"], r["special_midpoint_value"]
        if pd.isna(mn):  # pick-one question: approve = chose this option
            A[sid] = np.where(x.isna(), np.nan, (x == mx).astype(float))
        else:
            lo, hi = min(mx, mn), max(mx, mn)
            a = (x - mn) / (mx - mn)
            a = a.where((x >= lo) & (x <= hi))
            if pd.notna(mid):
                a = a.where(x != mid, 0.5)
            A[sid] = a
    A["country"] = raw[country] if country else "ALL"
    return A


# ---------------------------------------------------------------- helpers
def label(sid, stmts, n=60):
    t = stmts.loc[sid, "Worldview_Statement"]
    return t if len(t) <= n else t[: n - 1] + "…"


def pair_table(C: pd.DataFrame, stmts: pd.DataFrame, name: str) -> pd.Series:
    """Upper-triangle pairs, excluding pairs built from the same WVS question."""
    idx = C.index
    q = stmts.loc[idx, "same_question"]
    vals = {}
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            if q.iloc[i] != q.iloc[j]:
                vals[(idx[i], idx[j])] = C.iat[i, j]
    return pd.Series(vals, name=name)


def two_clusters(C: pd.DataFrame) -> pd.Series:
    D = 1 - C.fillna(0).values
    np.fill_diagonal(D, 0)
    iu = np.triu_indices(len(C), 1)
    Z = linkage(D[iu], method="average")
    return pd.Series(fcluster(Z, 2, criterion="maxclust"), index=C.index)


# ---------------------------------------------------------------- main
def main(wvs_path: str | None) -> None:
    (OUT / "results.txt").write_text("", encoding="utf-8")
    S = load_statements()
    prog = (S["worldview"] == "progressive").astype(int)
    log(f"Statements: {len(S)} ({prog.sum()} progressive, {len(S) - prog.sum()} conservative)")

    # ---------------- LLM side
    X, info = load_runs(S)
    log(f"LLM agents: {len(X):,} from {info['run'].nunique()} runs")
    main_runs = info["N"] == 100
    Xm, infom = X[main_runs.values], info[main_runs]

    # Adoption share: share of agents (pooled over runs) holding each statement
    adopt = Xm.mean().rename("llm_adoption")
    by_cond = Xm.groupby([infom["M"].values, infom["post"].values]).mean().T
    by_cond.columns = [f"M{m}_{p}" for m, p in by_cond.columns]

    # RQ3 (LLM side): does the LLM prefer progressive statements?
    held = Xm.sum()
    share_prog_held = (held * prog).sum() / held.sum()
    log(f"\nRQ3  Share of held statements that are progressive: {share_prog_held:.1%} "
        f"(pool: {prog.mean():.1%})")
    for m in sorted(infom["M"].unique()):
        for p in sorted(infom["post"].unique()):
            sel = ((infom["M"] == m) & (infom["post"] == p)).values
            if sel.sum():
                h = Xm[sel].sum()
                log(f"     M={m:<2} post={p:<4}: {(h * prog).sum() / h.sum():.1%} progressive "
                    f"({infom[sel]['run'].nunique()} runs)")

    # Each agent's position on the human WVS dimension (authors' WVS_PC1)
    pc1 = S["WVS_PC1"]
    agent_pc1 = (Xm * pc1).sum(axis=1) / Xm.sum(axis=1)
    infom = infom.assign(agent_pc1=agent_pc1.values)
    log(f"     Mean WVS_PC1 of agents' worldviews: {agent_pc1.mean():+.3f} "
        f"(pool mean {pc1.mean():+.3f}; negative = progressive side)")
    r_ad_pc1 = spearmanr(adopt, pc1)
    log(f"     Spearman(adoption, WVS_PC1) = {r_ad_pc1.statistic:+.2f} (p={r_ad_pc1.pvalue:.3g})")

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.hist(agent_pc1, bins=40, color="tab:blue", alpha=.8)
    ax.axvline(pc1.mean(), color="k", ls="--", lw=1, label="mean of all 100 statements")
    ax.set_xlabel("Agent worldview position on WVS PC1 (negative = progressive)")
    ax.set_ylabel("Agents")
    ax.legend(frameon=False)
    ax.set_title("LLM agents' worldviews on the human value dimension")
    fig.tight_layout(); fig.savefig(OUT / "fig1_agent_positions.png"); plt.close(fig)

    # Co-occurrence: correlation of statements across agents (within runs pooled)
    held_any = Xm.columns[Xm.sum() >= 20]
    C_llm = Xm[held_any].corr()

    # RQ4 (LLM side): LLM-derived dimension vs WVS_PC1
    pca_llm = PCA(1).fit(Xm[held_any] - Xm[held_any].mean())
    llm_pc1 = pd.Series(pca_llm.components_[0], index=held_any)
    if np.corrcoef(llm_pc1, pc1[held_any])[0, 1] < 0:
        llm_pc1 = -llm_pc1
    r = pearsonr(llm_pc1, pc1[held_any])
    log(f"\nRQ1/RQ4  LLM co-adoption PC1 vs WVS_PC1 (n={len(held_any)} statements): "
        f"r = {r.statistic:+.2f} (p={r.pvalue:.3g})")

    fig, ax = plt.subplots(figsize=(6, 5))
    col = np.where(prog[held_any] == 1, "tab:blue", "tab:red")
    ax.scatter(pc1[held_any], llm_pc1, c=col, s=20)
    for sid in held_any:
        if abs(llm_pc1[sid]) > np.quantile(abs(llm_pc1), .85) or abs(pc1[sid]) > .7:
            ax.annotate(label(sid, S, 35), (pc1[sid], llm_pc1[sid]), fontsize=6)
    ax.axhline(0, c="grey", lw=.5); ax.axvline(0, c="grey", lw=.5)
    ax.set_xlabel("Position in human answers (WVS PC1)")
    ax.set_ylabel("Position in LLM worldviews (co-adoption PC1)")
    ax.set_title(f"Do statements sit on the same side? r = {r.statistic:.2f}\n"
                 "blue = labelled progressive, red = conservative")
    fig.tight_layout(); fig.savefig(OUT / "fig2_llm_vs_wvs_dimension.png"); plt.close(fig)

    # Label check: is the authors' label on the same side as WVS PC1?
    mismatch = S[((S["worldview"] == "progressive") & (pc1 > 0)) |
                 ((S["worldview"] == "conservative") & (pc1 < 0))]
    log(f"     Statements whose label disagrees with WVS_PC1 side: {len(mismatch)} of {len(S)}")

    # Top / bottom adopted
    table = pd.DataFrame({"statement": S["Worldview_Statement"], "label": S["worldview"],
                          "WVS_PC1": pc1, "llm_adoption": adopt}).join(by_cond)
    log("\nMost adopted by LLM agents:")
    for sid, v in adopt.sort_values(ascending=False).head(10).items():
        log(f"  {v:6.1%}  [{S.loc[sid, 'worldview'][:4]}] {label(sid, S, 80)}")
    log("Never or almost never adopted (< 0.5%):")
    for sid, v in adopt[adopt < .005].items():
        log(f"  {v:6.1%}  [{S.loc[sid, 'worldview'][:4]}] {label(sid, S, 80)}")

    # ---------------- WVS side
    if wvs_path:
        A = load_wvs(wvs_path, S)
        cols = [c for c in S.index if c in A.columns]
        log(f"\nWVS respondents: {len(A):,}, countries: {A['country'].nunique()}")
        human = A[cols].mean().rename("human_approval")
        table = table.join(human)

        # Sanity check: reproduce the authors' PC1
        Z = A[cols].dropna()
        log(f"Complete cases for PCA: {len(Z):,}")
        pca_h = PCA(3).fit((Z - Z.mean()) / Z.std(ddof=0))
        h_pc1 = pd.Series(pca_h.components_[0], index=cols)
        if np.corrcoef(h_pc1, pc1[cols])[0, 1] < 0:
            h_pc1 = -h_pc1
        log(f"Our PC1 explains {pca_h.explained_variance_ratio_[0]:.1%}; "
            f"correlation with authors' WVS_PC1: r = {np.corrcoef(h_pc1, pc1[cols])[0, 1]:.2f}")
        table["our_PC1"] = h_pc1

        # RQ3: popularity among LLM agents vs approval among humans
        rr = spearmanr(adopt[cols], human)
        log(f"\nRQ3  Spearman(LLM adoption, human approval) = {rr.statistic:+.2f} (p={rr.pvalue:.3g})")
        z = lambda v: (v.rank(pct=True))
        gap = (z(adopt[cols]) - z(human)).rename("rank_gap")
        table = table.join(gap)
        log("     LLM over-adopts (high LLM rank, low human rank):")
        for sid, v in gap.sort_values(ascending=False).head(8).items():
            log(f"       {label(sid, S, 70)}  [{S.loc[sid, 'worldview']}]")
        log("     LLM under-adopts:")
        for sid, v in gap.sort_values().head(8).items():
            log(f"       {label(sid, S, 70)}  [{S.loc[sid, 'worldview']}]")

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(human, adopt[cols], c=np.where(prog[cols] == 1, "tab:blue", "tab:red"), s=20)
        for sid in gap.abs().sort_values().tail(10).index:
            ax.annotate(label(sid, S, 35), (human[sid], adopt[sid]), fontsize=6)
        ax.set_xlabel("Human approval (WVS, 0 to 1)")
        ax.set_ylabel("Share of LLM agents holding statement")
        ax.set_title(f"Popular with people vs popular with LLM agents\nSpearman = {rr.statistic:.2f}; "
                     "blue = progressive, red = conservative")
        fig.tight_layout(); fig.savefig(OUT / "fig3_human_vs_llm_popularity.png"); plt.close(fig)

        # RQ2: do statements that go together for people also go together for LLM agents?
        C_h = A[cols].corr()
        common = [c for c in held_any if c in cols]
        p_h = pair_table(C_h.loc[common, common], S, "human_r")
        p_l = pair_table(C_llm.loc[common, common], S, "llm_r")
        pairs = pd.concat([p_h, p_l], axis=1).dropna()
        rp = spearmanr(pairs["human_r"], pairs["llm_r"])
        log(f"\nRQ2  Statement pairs (different questions): {len(pairs):,}; "
            f"Spearman(human r, LLM r) = {rp.statistic:+.2f} (p={rp.pvalue:.3g})")
        pairs.to_csv(OUT / "pair_correlations.csv", encoding="utf-8")

        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.scatter(pairs["human_r"], pairs["llm_r"], s=4, alpha=.3)
        ax.axhline(0, c="grey", lw=.5); ax.axvline(0, c="grey", lw=.5)
        ax.set_xlabel("Correlation in human answers (WVS)")
        ax.set_ylabel("Correlation in LLM worldviews")
        ax.set_title(f"Do the same statements go together?\nSpearman = {rp.statistic:.2f}, "
                     f"{len(pairs):,} pairs")
        fig.tight_layout(); fig.savefig(OUT / "fig4_pair_correlations.png"); plt.close(fig)

        # RQ1: two clusters in humans vs LLM
        cl_h = two_clusters(C_h.loc[common, common])
        cl_l = two_clusters(C_llm.loc[common, common])
        log(f"\nRQ1  Two-cluster agreement human vs LLM (adjusted Rand index): "
            f"{adjusted_rand_score(cl_h, cl_l):.2f}")
        log(f"     Human clusters vs progressive/conservative label: "
            f"ARI = {adjusted_rand_score(cl_h, S.loc[common, 'worldview']):.2f}")
        table["human_cluster"] = cl_h
        table["llm_cluster"] = cl_l

        # Countries: which country's people are closest to the LLM?
        by_c = A.groupby("country")[cols].mean()
        fit = by_c.apply(lambda r: spearmanr(r, adopt[cols]).statistic, axis=1).sort_values()
        fit.rename("spearman_with_llm").to_csv(OUT / "country_similarity.csv", encoding="utf-8")
        log("\nCountries whose answers are most similar to LLM preferences:")
        for c, v in fit.tail(5)[::-1].items():
            log(f"  {c}: {v:+.2f}")
        log("Least similar:")
        for c, v in fit.head(5).items():
            log(f"  {c}: {v:+.2f}")

    table.sort_values("llm_adoption", ascending=False).to_csv(OUT / "statements_results.csv",
                                                               encoding="utf-8")
    log(f"\nDone. Results in {OUT}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
