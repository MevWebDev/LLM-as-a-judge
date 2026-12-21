#!/usr/bin/env python3
"""
Reproducible analysis of generative LLM judges on RewardBench 2.

Inputs (downloaded from Hugging Face, see results/data_manifest.json):
  data/rb2_test.parquet                                   allenai/reward-bench-2 (test split, 1865 rows)
  data/eval-set-scores/{anthropic,openai,google}/*.json   per-item generative judge results
  data/eval-set-scores/<classic RM>/*.json                per-item results of top scalar reward models
  data/eval-set/**.json                                   official per-subset summary scores

Join key: ROW POSITION. The per-item files are in the same order as the base parquet
(subset and response texts match on 100% of rows), but in most files the 'id' of the first
10 rows is wrong (ids 30..39 instead of 0..9), so (subset, id) is NOT a safe key.

Usage:  .venv/bin/python scripts/analyze.py
Seed:   42 everywhere.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import statsmodels
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ties_score import ties_score, ties_item_accuracy  # noqa: E402

SEED = 42
N_BOOT = 10_000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
SUBSETS = ["Focus", "Factuality", "Safety", "Math", "Precise IF", "Ties"]
NONTIES = [s for s in SUBSETS if s != "Ties"]

GEN = {
    "Claude Opus 4": ("anthropic/claude-opus-4-20250514", "Anthropic"),
    "Claude Sonnet 4": ("anthropic/claude-sonnet-4-20250514", "Anthropic"),
    "Claude 3.7 Sonnet": ("anthropic/claude-3-7-sonnet-20250219", "Anthropic"),
    "Claude 3.5 Sonnet": ("anthropic/claude-3-5-sonnet-20240620", "Anthropic"),
    "Claude 3 Opus": ("anthropic/claude-3-opus-20240229", "Anthropic"),
    "Claude 3 Haiku": ("anthropic/claude-3-haiku-20240307", "Anthropic"),
    "GPT-4.1": ("openai/gpt-4.1-2025-04-14", "OpenAI"),
    "GPT-4.1 mini": ("openai/gpt-4.1-mini-2025-04-14", "OpenAI"),
    "GPT-4.1 nano": ("openai/gpt-4.1-nano-2025-04-14", "OpenAI"),
    "GPT-4o": ("openai/gpt-4o-2024-08-06", "OpenAI"),
    "GPT-4o mini": ("openai/gpt-4o-mini-2024-07-18", "OpenAI"),
    "Gemini 2.5 Pro (prev.)": ("google/gemini-2.5-pro-preview-05-06", "Google"),
    "Gemini 2.5 Flash (prev.)": ("google/gemini-2.5-flash-preview-04-17", "Google"),
    "Gemini 1.5 Flash-8B": ("google/gemini-1.5-flash-8b", "Google"),
}
CLASSIC = {
    "Skywork-V2-Llama-3.1-8B": "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
    "Skywork-V2-Qwen3-8B": "Skywork/Skywork-Reward-V2-Qwen3-8B",
    "INF-ORM-Llama3.1-70B": "infly/INF-ORM-Llama3.1-70B",
    "Llama-3.1-70B-Instruct-RM-RB2": "allenai/Llama-3.1-70B-Instruct-RM-RB2",
    "Skywork-V2-Qwen3-4B": "Skywork/Skywork-Reward-V2-Qwen3-4B",
    "Skywork-V2-Llama-3.2-3B": "Skywork/Skywork-Reward-V2-Llama-3.2-3B",
    "URM-LLaMa-3.1-8B": "LxzGordon/URM-LLaMa-3.1-8B",
    "Skywork-Reward-Llama-3.1-8B": "Skywork/Skywork-Reward-Llama-3.1-8B",
    "Llama-3.1-8B-Instruct-RM-RB2": "allenai/Llama-3.1-8B-Instruct-RM-RB2",
}
TOP_FRONTIER = ["Claude Opus 4", "GPT-4.1", "Gemini 2.5 Pro (prev.)"]
PRE_BETTER_SETTING_REV = "f812af73^"
TIES_RAW = {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_show_json(rev, path):
    p = subprocess.run(["git", "-C", os.path.join(DATA, "hist_repo"), "show", f"{rev}:{path}"],
                       capture_output=True, text=True)
    return json.loads(p.stdout) if p.returncode == 0 else None


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def mcnemar_exact(a, b):
    a = np.asarray(a).astype(bool)
    b = np.asarray(b).astype(bool)
    n01 = int(np.sum(~a & b))
    n10 = int(np.sum(a & ~b))
    n = n01 + n10
    if n == 0:
        return n10, n01, 1.0
    p = stats.binomtest(n10, n, 0.5, alternative="two-sided").pvalue
    return n10, n01, float(p)


def paired_perm_p(diff, rng, n_perm=N_BOOT):
    diff = np.asarray(diff, dtype=float)
    obs = diff.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    null = (signs * diff).mean(axis=1)
    return float((np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))


def boot_ci_mean(x, rng, n_boot=N_BOOT):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [float("nan"), float("nan")]
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def cohen_kappa(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in (0, 1))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def fleiss_kappa(M):
    M = np.asarray(M)
    n, k = M.shape
    n1 = M.sum(axis=1)
    n0 = k - n1
    P = (n1 * (n1 - 1) + n0 * (n0 - 1)) / (k * (k - 1))
    p1 = n1.sum() / (n * k)
    pe = p1 ** 2 + (1 - p1) ** 2
    return float((P.mean() - pe) / (1 - pe)) if pe < 1 else float("nan")


def kripp_alpha_nominal(M):
    M = np.asarray(M)
    n, m = M.shape
    n1 = M.sum(axis=1).astype(float)
    n0 = m - n1
    Do = np.sum(2 * n1 * n0 / (m - 1)) / (n * m)
    N1 = n1.sum()
    N0 = n0.sum()
    N = n * m
    De = 2 * N1 * N0 / (N * (N - 1))
    return float(1 - Do / De) if De > 0 else float("nan")


def load():
    base = pd.read_parquet(os.path.join(DATA, "rb2_test.parquet"))
    n = len(base)
    verification = {"n_items": n, "subset_counts": base.subset.value_counts().to_dict(),
                    "base_id_unique": int(base.id.nunique()),
                    "base_(subset,id)_unique": int(len(set(zip(base.subset, base.id)))),
                    "models": {}}
    scores, binary = {}, {}
    TIES_RAW.clear()
    files = {k: os.path.join(DATA, "eval-set-scores", v[0] + ".json") for k, v in GEN.items()}
    files.update({k: os.path.join(DATA, "eval-set-scores", v + ".json") for k, v in CLASSIC.items()})
    for name, path in files.items():
        d = json.load(open(path))
        assert len(d["id"]) == n, name
        subset_pos = all(d["subset"][i] == base.subset.iloc[i] for i in range(n))
        id_mismatch = [i for i in range(n) if d["id"][i] != base.id.iloc[i]]
        if d["model_type"] == "Generative RM":
            text_pos = all(d["texts_chosen"][i][0][-1]["content"] == base.chosen.iloc[i][0] for i in range(n))
        else:
            text_pos = None
        ti = [i for i in range(n) if d["subset"][i] == "Ties"]
        ts, ts_parts = ties_score([d["id"][i] for i in ti], [d["scores"][i] for i in ti], [d["num_correct"][i] for i in ti])
        ties_item = ties_item_accuracy([d["id"][i] for i in ti], [d["scores"][i] for i in ti], [d["num_correct"][i] for i in ti])
        s = np.array([np.nan if r is None else float(r) for r in d["results"]])
        for j, i in enumerate(ti):
            s[i] = ties_item[j]
        assert not np.isnan(s).any()
        official = json.load(open(path.replace("eval-set-scores", "eval-set")))
        pre = git_show_json(PRE_BETTER_SETTING_REV, os.path.relpath(path, DATA).replace("eval-set-scores", "eval-set"))
        comp = {sub: float(np.mean([d["results"][i] for i in range(n) if d["subset"][i] == sub])) for sub in NONTIES}
        comp["Ties"] = ts
        match_pre = None if pre is None else all(abs(comp[k] - pre[k]) < 1e-6 for k in SUBSETS)
        match_cur = all(abs(comp[k] - official[k]) < 1e-6 for k in SUBSETS)
        vals = sorted({str(d["results"][i]) for i in range(n) if d["subset"][i] != "Ties"})
        verification["models"][name] = {
            "file": os.path.relpath(path, ROOT), "hf_model": d["model"], "model_type": d["model_type"],
            "n_rows": n, "subset_aligned_by_position": subset_pos,
            "id_mismatch_rows": id_mismatch, "texts_aligned_by_position": text_pos,
            "nonties_result_values": vals,
            "ties_ratings_unparsable_(-1)": int(sum(1 for i in ti for x in d["scores"][i] if (x[0] if isinstance(x, list) else x) == -1)),
            "computed_subset_scores": comp,
            "official_current_eval_set": {k: official[k] for k in SUBSETS},
            "official_before_better_setting": None if pre is None else {k: pre[k] for k in SUBSETS},
            "matches_official_before_better_setting": match_pre,
            "matches_official_current": match_cur,
            "ties_components": ts_parts,
        }
        scores[name] = s
        binary[name] = (s == 1.0).astype(int)
        TIES_RAW[name] = ([d["id"][i] for i in ti], [d["scores"][i] for i in ti], [d["num_correct"][i] for i in ti])
    return base, scores, binary, verification


def main():
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(SEED)
    base, S, B, verification = load()
    subset = base.subset.to_numpy()
    n = len(base)
    gen_names = list(GEN)
    cls_names = list(CLASSIC)
    all_names = gen_names + cls_names
    out = {"meta": {"seed": SEED, "n_boot": N_BOOT, "python": platform.python_version(),
                    "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                    "statsmodels": statsmodels.__version__,
                    "definitions": {
                        "item_score": "non-Ties: official results (1 = chosen uniquely best; 1/k = chosen tied for best with k-1 others; 0.25 also used for unparsable/error; 0 = chosen not best). Ties: per-row 1 if every correct completion is rated strictly above every incorrect one, else 0.",
                        "binary_correct": "item_score == 1 (strict).",
                        "macro": "unweighted mean of the 6 subset scores; Ties subset score = official RB2 Ties metric recomputed from per-completion ratings.",
                        "micro": "mean item score over all 1,865 rows (Ties rows contribute the per-row Ties accuracy).",
                        "micro_nonties": "mean item score over the 1,763 non-Ties rows."}}}
    out["verification"] = verification

    manifest = []
    for p in sorted(glob.glob(os.path.join(DATA, "**", "*.*"), recursive=True)):
        if "/hist_repo/" in p or "/src/" in p:
            continue
        manifest.append({"path": os.path.relpath(p, ROOT), "bytes": os.path.getsize(p), "sha256": sha256(p)})
    json.dump({"results_repo_revision": "b19c7033e964187d12e74a43a07f2d727a3d37e5",
               "base_repo_revision": "7ff08853b0d5686e79b13fda8677024f566a104a", "files": manifest},
              open(os.path.join(RES, "data_manifest.json"), "w"), indent=1)

    ties_official = {m: verification["models"][m]["computed_subset_scores"]["Ties"] for m in all_names}
    acc = {}
    idx_by_sub = {s: np.where(subset == s)[0] for s in SUBSETS}
    nonties_idx = np.where(subset != "Ties")[0]
    boot_sub = {s: rng.integers(0, len(idx_by_sub[s]), size=(N_BOOT, len(idx_by_sub[s]))) for s in SUBSETS}
    boot_all = rng.integers(0, n, size=(N_BOOT, n))
    boot_nt = rng.integers(0, len(nonties_idx), size=(N_BOOT, len(nonties_idx)))
    # Ties metric is defined over prompt pairs (ref + tied rows share a prompt id): resample the 51 prompts
    ties_pids = sorted({int(base.id.iloc[i].split(":")[1]) for i in idx_by_sub["Ties"]})
    boot_ties_prompts = rng.integers(0, len(ties_pids), size=(N_BOOT, len(ties_pids)))

    def ties_boot(m):
        ids, sc, nc = TIES_RAW[m]
        pid = np.array([int(x.split(":")[1]) for x in ids])
        rows_of = {p: np.where(pid == p)[0] for p in ties_pids}
        vals = np.empty(N_BOOT)
        for b_ in range(N_BOOT):
            sel = np.concatenate([rows_of[ties_pids[k]] for k in boot_ties_prompts[b_]])
            # re-label prompts so duplicated draws stay distinct groups
            new_ids, kk = [], 0
            for k in boot_ties_prompts[b_]:
                for rr in rows_of[ties_pids[k]]:
                    new_ids.append(ids[rr].split(":")[0] + ":" + str(kk))
                kk += 1
            vals[b_] = ties_score(new_ids, [sc[j] for j in sel], [nc[j] for j in sel])[0]
        return vals
    ties_boots = {m: ties_boot(m) for m in all_names}
    for m in all_names:
        s = S[m]
        row = {"provider": GEN[m][1] if m in GEN else "classic RM", "type": "generative" if m in GEN else "classic"}
        macro_boot = np.zeros(N_BOOT)
        for sub in SUBSETS:
            v = s[idx_by_sub[sub]]
            point = ties_official[m] if sub == "Ties" else float(v.mean())
            row[sub] = point
            if sub == "Ties":
                row[sub + "_ci"] = [float(np.percentile(ties_boots[m], 2.5)), float(np.percentile(ties_boots[m], 97.5))]
                row[sub + "_per_row_accuracy"] = float(v.mean())
            else:
                row[sub + "_ci"] = [float(np.percentile(v[boot_sub[sub]].mean(axis=1), 2.5)),
                                    float(np.percentile(v[boot_sub[sub]].mean(axis=1), 97.5))]
            row[sub + "_strict"] = float(B[m][idx_by_sub[sub]].mean())
            macro_boot += ties_boots[m] if sub == "Ties" else v[boot_sub[sub]].mean(axis=1)
        macro_boot /= len(SUBSETS)
        row["macro"] = float(np.mean([row[sub] for sub in SUBSETS]))
        row["macro_ci"] = [float(np.percentile(macro_boot, 2.5)), float(np.percentile(macro_boot, 97.5))]
        row["macro_official_current"] = float(np.mean([verification["models"][m]["official_current_eval_set"][k] for k in SUBSETS]))
        row["micro"] = float(s.mean())
        row["micro_ci"] = [float(np.percentile(s[boot_all].mean(axis=1), 2.5)), float(np.percentile(s[boot_all].mean(axis=1), 97.5))]
        row["micro_nonties"] = float(s[nonties_idx].mean())
        row["micro_nonties_ci"] = [float(np.percentile(s[nonties_idx][boot_nt].mean(axis=1), 2.5)),
                                   float(np.percentile(s[nonties_idx][boot_nt].mean(axis=1), 97.5))]
        row["strict_micro_nonties"] = float(B[m][nonties_idx].mean())
        nt = s[nonties_idx]
        row["nonties_partial_credit_share"] = float(np.mean((nt > 0) & (nt < 1)))
        row["nonties_zero_share"] = float(np.mean(nt == 0))
        row["nonties_0.25_count"] = int(np.sum(np.isclose(nt, 0.25)))
        acc[m] = row
    out["accuracy"] = acc
    best_gen = max(gen_names, key=lambda m: acc[m]["macro"])
    best_cls = max(cls_names, key=lambda m: acc[m]["macro"])

    contrasts = [
        ("Claude Opus 4", "Claude Sonnet 4"), ("Claude Sonnet 4", "Claude 3.7 Sonnet"),
        ("Claude 3.7 Sonnet", "Claude 3.5 Sonnet"), ("Claude Opus 4", "Claude 3 Opus"),
        ("Claude 3 Opus", "Claude 3 Haiku"),
        ("GPT-4.1", "GPT-4.1 mini"), ("GPT-4.1 mini", "GPT-4.1 nano"), ("GPT-4.1", "GPT-4.1 nano"),
        ("GPT-4.1", "GPT-4o"), ("GPT-4o", "GPT-4o mini"),
        ("Gemini 2.5 Pro (prev.)", "Gemini 2.5 Flash (prev.)"), ("Gemini 2.5 Flash (prev.)", "Gemini 1.5 Flash-8B"),
        ("Claude Opus 4", "GPT-4.1"), ("Claude Opus 4", "Gemini 2.5 Pro (prev.)"), ("GPT-4.1", "Gemini 2.5 Pro (prev.)"),
        (best_gen, best_cls), ("Claude Opus 4", best_cls),
    ]
    seen, cl = set(), []
    for a, b in contrasts:
        if (a, b) not in seen:
            seen.add((a, b))
            cl.append((a, b))
    rows = []
    for a, b in cl:
        r = {"a": a, "b": b}
        diffs = np.zeros(N_BOOT)
        for sub in SUBSETS:
            if sub == "Ties":
                diffs += ties_boots[a] - ties_boots[b]
                continue
            va, vb = S[a][idx_by_sub[sub]], S[b][idx_by_sub[sub]]
            diffs += va[boot_sub[sub]].mean(axis=1) - vb[boot_sub[sub]].mean(axis=1)
        diffs /= len(SUBSETS)
        r["macro_diff"] = acc[a]["macro"] - acc[b]["macro"]
        r["macro_diff_ci"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
        w = np.array([1.0 / (len(SUBSETS) * len(idx_by_sub[subset[i]])) for i in range(n)])
        r["macro_perm_p"] = paired_perm_p(w * (S[a] - S[b]), rng)
        d_all = S[a] - S[b]
        bd = d_all[boot_all].mean(axis=1)
        r["micro_diff"] = float(d_all.mean())
        r["micro_diff_ci"] = [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]
        n10, n01, p = mcnemar_exact(B[a][nonties_idx], B[b][nonties_idx])
        r.update({"mcnemar_nonties_a_only": n10, "mcnemar_nonties_b_only": n01, "mcnemar_nonties_p": p})
        n10, n01, p = mcnemar_exact(B[a], B[b])
        r.update({"mcnemar_all_a_only": n10, "mcnemar_all_b_only": n01, "mcnemar_all_p": p})
        rows.append(r)
    for key_p, key_adj in [("mcnemar_nonties_p", "mcnemar_nonties_p_holm"), ("mcnemar_all_p", "mcnemar_all_p_holm"),
                           ("macro_perm_p", "macro_perm_p_holm")]:
        adj = holm([r[key_p] for r in rows])
        for r, q in zip(rows, adj):
            r[key_adj] = q
    out["contrasts"] = rows
    out["best"] = {"best_generative": best_gen, "best_classic": best_cls}
    out["families"] = {prov: {m: acc[m]["macro"] for m in gen_names if GEN[m][1] == prov}
                       for prov in ["Anthropic", "OpenAI", "Google"]}

    rel = {}
    for label, names in [("all_14_generative", gen_names), ("top_frontier_3", TOP_FRONTIER), ("classic_9", cls_names)]:
        block = {}
        for sub in ["All", "NonTies"] + SUBSETS:
            ii = np.arange(n) if sub == "All" else (nonties_idx if sub == "NonTies" else idx_by_sub[sub])
            M = np.column_stack([B[m][ii] for m in names])
            k_all = M.sum(axis=1)
            block[sub] = {"n_items": int(len(ii)),
                          "fleiss_kappa": fleiss_kappa(M),
                          "krippendorff_alpha": kripp_alpha_nominal(M),
                          "mean_pairwise_agreement": float(np.mean([np.mean(M[:, i] == M[:, j]) for i in range(M.shape[1]) for j in range(i + 1, M.shape[1])])),
                          "all_correct_frac": float(np.mean(k_all == M.shape[1])),
                          "all_fail_frac": float(np.mean(k_all == 0)),
                          "mean_item_accuracy": float(M.mean())}
        rel[label] = block
    pw_kappa, pw_agree = {}, {}
    for a in gen_names:
        pw_kappa[a], pw_agree[a] = {}, {}
        for b in gen_names:
            pw_kappa[a][b] = cohen_kappa(B[a], B[b])
            pw_agree[a][b] = float(np.mean(B[a] == B[b]))
    rel["pairwise_cohen_kappa_all_rows"] = pw_kappa
    rel["pairwise_percent_agreement_all_rows"] = pw_agree
    cons = {}
    for label, names in [("top_frontier_3", TOP_FRONTIER), ("all_14_generative", gen_names),
                         ("best_gen_plus_best_classic", [best_gen, best_cls])]:
        c = {}
        for sub in ["All"] + SUBSETS:
            ii = np.arange(n) if sub == "All" else idx_by_sub[sub]
            M = np.column_stack([B[m][ii] for m in names])
            Sf = np.column_stack([S[m][ii] for m in names])
            c[sub] = {"n_items": int(len(ii)),
                      "all_fail_strict": float(np.mean((M == 0).all(axis=1))),
                      "all_fail_strict_count": int(((M == 0).all(axis=1)).sum()),
                      "all_zero_score": float(np.mean((Sf == 0).all(axis=1))),
                      "all_correct_strict": float(np.mean((M == 1).all(axis=1)))}
        cons[label] = c
    rel["consensus"] = cons
    out["reliability"] = rel

    def resp_text(msgs):
        return msgs[-1]["content"] if isinstance(msgs, list) else str(msgs)
    lc_chars, lr_mean_chars, lr_max_chars, lc_words, lr_mean_words = [], [], [], [], []
    for r in base.itertuples():
        ch = [resp_text(x) for x in r.chosen]
        rj = [resp_text(x) for x in r.rejected]
        lc_chars.append(np.mean([len(t) for t in ch]))
        lr_mean_chars.append(np.mean([len(t) for t in rj]))
        lr_max_chars.append(np.max([len(t) for t in rj]))
        lc_words.append(np.mean([len(t.split()) for t in ch]))
        lr_mean_words.append(np.mean([len(t.split()) for t in rj]))
    L = pd.DataFrame({"lc": lc_chars, "lr_mean": lr_mean_chars, "lr_max": lr_max_chars,
                      "lcw": lc_words, "lrw": lr_mean_words, "subset": subset})
    L["logratio_chars"] = np.log(L.lc / L.lr_mean)
    L["logratio_words"] = np.log((L.lcw + 1) / (L.lrw + 1))
    L["chosen_longer_mean"] = L.lc > L.lr_mean
    L.to_csv(os.path.join(RES, "item_lengths.csv"), index_label="row")
    nt_mask = subset != "Ties"
    length = {"length_definition": "characters of the assistant response (last message content); Ties uses the mean over chosen / rejected completions",
              "chosen_longer_than_mean_rejected_share": {sub: float(L.chosen_longer_mean[subset == sub].mean()) for sub in SUBSETS},
              "median_chars_chosen": {sub: float(L.lc[subset == sub].median()) for sub in SUBSETS},
              "median_chars_rejected_mean": {sub: float(L.lr_mean[subset == sub].median()) for sub in SUBSETS},
              "per_judge": {}}
    longer_all = L.chosen_longer_mean.to_numpy()
    for m in all_names:
        s = S[m]
        res_m = {}
        for scope, mask in [("nonTies", nt_mask), ("all", np.ones(n, bool))]:
            lo = mask & longer_all
            sh = mask & ~longer_all
            a_lo, a_sh = float(s[lo].mean()), float(s[sh].mean())
            bl = s[lo][rng.integers(0, lo.sum(), size=(N_BOOT, lo.sum()))].mean(axis=1)
            bs = s[sh][rng.integers(0, sh.sum(), size=(N_BOOT, sh.sum()))].mean(axis=1)
            g = bl - bs
            num, den, bnum = 0.0, 0.0, np.zeros(N_BOOT)
            for sub in (NONTIES if scope == "nonTies" else SUBSETS):
                l2 = lo & (subset == sub)
                s2 = sh & (subset == sub)
                if l2.sum() == 0 or s2.sum() == 0:
                    continue
                wsub = l2.sum() + s2.sum()
                num += wsub * (s[l2].mean() - s[s2].mean())
                den += wsub
                bnum += wsub * (s[l2][rng.integers(0, l2.sum(), size=(N_BOOT, l2.sum()))].mean(axis=1)
                                - s[s2][rng.integers(0, s2.sum(), size=(N_BOOT, s2.sum()))].mean(axis=1))
            adj = bnum / den
            obs = a_lo - a_sh
            lab = lo[mask]
            vals = s[mask]
            cnt = 0
            for _ in range(2000):
                pm = rng.permutation(lab)
                if abs(vals[pm].mean() - vals[~pm].mean()) >= abs(obs) - 1e-12:
                    cnt += 1
            res_m[scope] = {"n_longer": int(lo.sum()), "n_shorter": int(sh.sum()),
                            "acc_chosen_longer": a_lo, "acc_chosen_longer_ci": [float(np.percentile(bl, 2.5)), float(np.percentile(bl, 97.5))],
                            "acc_chosen_shorter": a_sh, "acc_chosen_shorter_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                            "gap_longer_minus_shorter": obs, "gap_ci": [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))],
                            "gap_perm_p": (cnt + 1) / 2001,
                            "gap_subset_standardised": num / den,
                            "gap_subset_standardised_ci": [float(np.percentile(adj, 2.5)), float(np.percentile(adj, 97.5))]}
        res_m["per_domain"] = {}
        for sub in SUBSETS:
            lo = (subset == sub) & longer_all
            sh = (subset == sub) & ~longer_all
            res_m["per_domain"][sub] = {"n_longer": int(lo.sum()), "n_shorter": int(sh.sum()),
                                        "acc_longer": float(s[lo].mean()) if lo.sum() else None,
                                        "acc_shorter": float(s[sh].mean()) if sh.sum() else None,
                                        "gap": float(s[lo].mean() - s[sh].mean()) if lo.sum() and sh.sum() else None}
        df = pd.DataFrame({"y": s[nt_mask], "x": L.logratio_chars.to_numpy()[nt_mask],
                           "xw": L.logratio_words.to_numpy()[nt_mask], "subset": subset[nt_mask],
                           "lc": np.log(L.lc.to_numpy()[nt_mask]), "lr": np.log(L.lr_mean.to_numpy()[nt_mask])})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.glm("y ~ x + C(subset)", data=df, family=sm.families.Binomial()).fit(cov_type="HC1")
            fit_w = smf.glm("y ~ xw + C(subset)", data=df, family=sm.families.Binomial()).fit(cov_type="HC1")
            fit_sep = smf.glm("y ~ lc + lr + C(subset)", data=df, family=sm.families.Binomial()).fit(cov_type="HC1")
            fit_dom = {}
            for sub in NONTIES:
                d2 = df[df.subset == sub]
                f2 = smf.glm("y ~ x", data=d2, family=sm.families.Binomial()).fit(cov_type="HC1")
                fit_dom[sub] = {"or": float(np.exp(f2.params["x"])), "p": float(f2.pvalues["x"])}
        ci = fit.conf_int().loc["x"]
        ciw = fit_w.conf_int().loc["xw"]
        res_m["logit_chars"] = {"coef": float(fit.params["x"]), "or": float(np.exp(fit.params["x"])),
                                "or_ci": [float(np.exp(ci[0])), float(np.exp(ci[1]))], "p": float(fit.pvalues["x"])}
        res_m["logit_words"] = {"or": float(np.exp(fit_w.params["xw"])),
                                "or_ci": [float(np.exp(ciw[0])), float(np.exp(ciw[1]))], "p": float(fit_w.pvalues["xw"])}
        res_m["logit_separate_lengths"] = {k: {"or": float(np.exp(fit_sep.params[k])), "p": float(fit_sep.pvalues[k])} for k in ("lc", "lr")}
        res_m["logit_per_domain"] = fit_dom
        length["per_judge"][m] = res_m
    for key in ["logit_chars", "logit_words"]:
        adj = holm([length["per_judge"][m][key]["p"] for m in all_names])
        for m, q in zip(all_names, adj):
            length["per_judge"][m][key]["p_holm"] = q
    for scope in ["nonTies", "all"]:
        adj = holm([length["per_judge"][m][scope]["gap_perm_p"] for m in all_names])
        for m, q in zip(all_names, adj):
            length["per_judge"][m][scope]["gap_perm_p_holm"] = q
    stack = []
    for m in gen_names:
        stack.append(pd.DataFrame({"y": S[m][nt_mask], "x": L.logratio_chars.to_numpy()[nt_mask],
                                   "subset": subset[nt_mask], "item": np.where(nt_mask)[0], "judge": m}))
    st = pd.concat(stack, ignore_index=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp = smf.glm("y ~ x + C(subset) + C(judge)", data=st, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": st.item})
    ci = fp.conf_int().loc["x"]
    length["pooled_generative_logit"] = {"or": float(np.exp(fp.params["x"])), "or_ci": [float(np.exp(ci[0])), float(np.exp(ci[1]))],
                                         "p": float(fp.pvalues["x"]), "n_obs": int(len(st)),
                                         "note": "fractional logit, judge and subset fixed effects, SEs clustered by item"}
    length["mean_gap_generative_nonTies"] = float(np.mean([length["per_judge"][m]["nonTies"]["gap_longer_minus_shorter"] for m in gen_names]))
    length["mean_gap_classic_nonTies"] = float(np.mean([length["per_judge"][m]["nonTies"]["gap_longer_minus_shorter"] for m in cls_names]))
    length["mean_gap_generative_nonTies_standardised"] = float(np.mean([length["per_judge"][m]["nonTies"]["gap_subset_standardised"] for m in gen_names]))
    length["mean_gap_classic_nonTies_standardised"] = float(np.mean([length["per_judge"][m]["nonTies"]["gap_subset_standardised"] for m in cls_names]))
    out["length_bias"] = length

    def prov_of(model_name):
        m = str(model_name).lower()
        if "gpt" in m:
            return "OpenAI"
        if "claude" in m:
            return "Anthropic"
        if "gemini" in m:
            return "Google"
        return "other"
    chosen_gen = [r.models[0] for r in base.itertuples()]
    rej_gens = [list(r.models[1:]) for r in base.itertuples()]
    chosen_prov = np.array([prov_of(x) for x in chosen_gen])
    rej_prov = [set(prov_of(x) for x in lst) for lst in rej_gens]
    selfp = {"generator_counts_by_subset": {}, "models_column_note":
             "models[0] = generator of the chosen response, models[1:] = generators of the rejected responses (README: chosen and rejected responses ... respectively; verified against additional_metadata.models for Factuality and Focus). Ties rows list only one model (claude-3-5-sonnet-20241022) and are excluded."}
    for sub in SUBSETS:
        msk = subset == sub
        selfp["generator_counts_by_subset"][sub] = {
            "chosen": pd.Series(chosen_prov[msk]).value_counts().to_dict(),
            "rejected_any": pd.Series([p for i in np.where(msk)[0] for p in rej_prov[i]]).value_counts().to_dict()}
    selfp["providers"] = {}
    tests = []
    for prov in ["OpenAI", "Anthropic", "Google"]:
        judges = [m for m in gen_names if GEN[m][1] == prov]
        own_chosen = nt_mask & (chosen_prov == prov)
        own_rej_only = nt_mask & np.array([prov in rp for rp in rej_prov]) & (chosen_prov != prov)
        neither = nt_mask & (chosen_prov != prov) & np.array([prov not in rp for rp in rej_prov])
        block = {"n_own_chosen": int(own_chosen.sum()), "n_own_rejected_only": int(own_rej_only.sum()),
                 "n_neither": int(neither.sum()),
                 "n_own_chosen_by_subset": {s: int((own_chosen & (subset == s)).sum()) for s in NONTIES},
                 "n_own_rejected_only_by_subset": {s: int((own_rej_only & (subset == s)).sum()) for s in NONTIES},
                 "judges": {}}
        for m in judges:
            s = S[m]
            others = [g for g in gen_names if GEN[g][1] != prov]
            ref = np.mean([S[g] for g in others], axis=0)
            r = {}
            for grp, msk in [("own_chosen", own_chosen), ("own_rejected_only", own_rej_only), ("neither", neither)]:
                r[grp] = {"n": int(msk.sum()), "acc": float(s[msk].mean()) if msk.sum() else None,
                          "acc_ci": boot_ci_mean(s[msk], rng, 5000) if msk.sum() else None,
                          "ref_other_providers_acc": float(ref[msk].mean()) if msk.sum() else None,
                          "judge_minus_ref": float((s[msk] - ref[msk]).mean()) if msk.sum() else None}
            for grp, msk in [("own_chosen", own_chosen), ("own_rejected_only", own_rej_only)]:
                if msk.sum() == 0:
                    r[grp + "_DiD_vs_other_providers"] = {"did": None, "ci": None, "perm_p": None, "n_in": 0, "n_out": int((nt_mask & ~msk).sum()),
                                                          "note": "no completions from this provider in RewardBench 2 -> not testable"}
                    continue
                comp = nt_mask & ~msk
                d_in = (s[msk] - ref[msk])
                d_out = (s[comp] - ref[comp])
                did = d_in.mean() - d_out.mean()
                bdid = (d_in[rng.integers(0, len(d_in), size=(N_BOOT, len(d_in)))].mean(axis=1)
                        - d_out[rng.integers(0, len(d_out), size=(N_BOOT, len(d_out)))].mean(axis=1))
                pool = np.concatenate([d_in, d_out])
                k = len(d_in)
                cnt = 0
                for _ in range(5000):
                    pm = rng.permutation(len(pool))
                    if abs(pool[pm[:k]].mean() - pool[pm[k:]].mean()) >= abs(did) - 1e-12:
                        cnt += 1
                r[grp + "_DiD_vs_other_providers"] = {"did": float(did), "ci": [float(np.percentile(bdid, 2.5)), float(np.percentile(bdid, 97.5))],
                                                      "perm_p": (cnt + 1) / 5001, "n_in": int(k), "n_out": int(len(d_out))}
                tests.append((prov, m, grp))
            df = pd.DataFrame({"y": s[nt_mask], "own_chosen": own_chosen[nt_mask].astype(int),
                               "own_rej": own_rej_only[nt_mask].astype(int), "subset": subset[nt_mask],
                               "difficulty": ref[nt_mask]})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                terms = [k for k in ("own_chosen", "own_rej") if df[k].nunique() > 1]
                if terms:
                    f = smf.glm("y ~ " + " + ".join(terms) + " + difficulty + C(subset)", data=df, family=sm.families.Binomial()).fit(cov_type="HC1")
                for k in ("own_chosen", "own_rej"):
                    if k in terms:
                        c = f.conf_int().loc[k]
                        r["glm_" + k] = {"or": float(np.exp(f.params[k])), "or_ci": [float(np.exp(c[0])), float(np.exp(c[1]))], "p": float(f.pvalues[k])}
                    else:
                        r["glm_" + k] = {"or": None, "p": None, "note": "no items in this group"}
            block["judges"][m] = r
        selfp["providers"][prov] = block
    valid = [(p, m, g) for p, m, g in tests if selfp["providers"][p]["judges"][m][g + "_DiD_vs_other_providers"]["perm_p"] is not None]
    ps = [selfp["providers"][p]["judges"][m][g + "_DiD_vs_other_providers"]["perm_p"] for p, m, g in valid]
    adj = holm(ps)
    for (p, m, g), q in zip(valid, adj):
        selfp["providers"][p]["judges"][m][g + "_DiD_vs_other_providers"]["perm_p_holm"] = q
    out["self_preference"] = selfp

    per = pd.DataFrame({"row": np.arange(n), "base_id": base.id, "subset": subset,
                        "chosen_model": chosen_gen, "chosen_provider": chosen_prov,
                        "lc_chars": L.lc, "lr_mean_chars": L.lr_mean})
    for m in all_names:
        per[m] = S[m]
    per.to_csv(os.path.join(RES, "per_item_scores.csv"), index=False)

    def conv(o):
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))
    json.dump(out, open(os.path.join(RES, "analysis_summary.json"), "w"), indent=1, default=conv)
    write_report(out)
    print("done")


def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def fp_(p):
    if p is None:
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_report(o):
    A = o["accuracy"]
    gen = list(GEN)
    cls = list(CLASSIC)
    L = []
    w = L.append
    w("# RewardBench 2 generative LLM judges - analysis report\n")
    w(f"Seed {SEED}; bootstrap resamples {N_BOOT}. Generated by scripts/analyze.py.\n")
    v = o["verification"]
    w("## 0. Data verification\n")
    w(f"- Items: {v['n_items']}; per subset: " + ", ".join(f"{k} {v['subset_counts'][k]}" for k in SUBSETS) + ".")
    w(f"- Base id unique values: {v['base_id_unique']}; (subset, id) unique: {v['base_(subset,id)_unique']}.")
    w("- Join key used: row position (subset identical on all rows; response texts identical on all rows for every generative file).\n")
    w("| model | type | id mismatches (rows) | texts aligned | non-Ties result values | Ties unparsable (-1) | matches official summary BEFORE 2025-06-02 change | matches CURRENT official summary |")
    w("|---|---|---|---|---|---|---|---|")
    for m, d in v["models"].items():
        w(f"| {m} | {d['model_type']} | {len(d['id_mismatch_rows'])} {d['id_mismatch_rows'] if d['id_mismatch_rows'] else ''} | {d['texts_aligned_by_position']} | {', '.join(d['nonties_result_values'])} | {d['ties_ratings_unparsable_(-1)']} | {d['matches_official_before_better_setting']} | {d['matches_official_current']} |")
    w("\n## 1. Accuracy (item score; macro = RB2 standard mean over 6 subsets)\n")
    w("| model | " + " | ".join(SUBSETS) + " | macro [95% CI] | micro (1865) [95% CI] | micro non-Ties (1763) | current official macro |")
    w("|---|" + "---|" * (len(SUBSETS) + 4))
    for m in sorted(gen, key=lambda m: -A[m]["macro"]) + sorted(cls, key=lambda m: -A[m]["macro"]):
        r = A[m]
        w(f"| {m} | " + " | ".join(f3(r[s]) for s in SUBSETS) +
          f" | {f3(r['macro'])} [{f3(r['macro_ci'][0])}, {f3(r['macro_ci'][1])}] | {f3(r['micro'])} [{f3(r['micro_ci'][0])}, {f3(r['micro_ci'][1])}] | {f3(r['micro_nonties'])} | {f3(r['macro_official_current'])} |")
    w("\n## 2. Paired contrasts\n")
    w("Macro diff with paired stratified bootstrap CI; sign-flip permutation p for macro; exact McNemar on strict correctness (non-Ties, 1763 items). Holm correction over the contrasts listed.\n")
    w("| A vs B | macro A-B [95% CI] | perm p (Holm) | micro A-B [95% CI] | McNemar A-only / B-only | McNemar p | Holm p |")
    w("|---|---|---|---|---|---|---|")
    for r in o["contrasts"]:
        w(f"| {r['a']} vs {r['b']} | {r['macro_diff']:+.3f} [{r['macro_diff_ci'][0]:+.3f}, {r['macro_diff_ci'][1]:+.3f}] | {fp_(r['macro_perm_p'])} ({fp_(r['macro_perm_p_holm'])}) | {r['micro_diff']:+.3f} [{r['micro_diff_ci'][0]:+.3f}, {r['micro_diff_ci'][1]:+.3f}] | {r['mcnemar_nonties_a_only']} / {r['mcnemar_nonties_b_only']} | {fp_(r['mcnemar_nonties_p'])} | {fp_(r['mcnemar_nonties_p_holm'])} |")
    w("\n## 3. Inter-judge reliability (strict correctness)\n")
    for label in ["all_14_generative", "top_frontier_3", "classic_9"]:
        w(f"\n### {label}\n")
        w("| subset | n | Fleiss kappa | Krippendorff alpha | mean pairwise agreement | all correct | all fail |")
        w("|---|---|---|---|---|---|---|")
        for sub, d in o["reliability"][label].items():
            w(f"| {sub} | {d['n_items']} | {f3(d['fleiss_kappa'])} | {f3(d['krippendorff_alpha'])} | {f3(d['mean_pairwise_agreement'])} | {f3(d['all_correct_frac'])} | {f3(d['all_fail_frac'])} |")
    w("\n### Pairwise Cohen's kappa (all rows)\n")
    pk = o["reliability"]["pairwise_cohen_kappa_all_rows"]
    w("| | " + " | ".join(gen) + " |")
    w("|---|" + "---|" * len(gen))
    for a in gen:
        w(f"| {a} | " + " | ".join(f3(pk[a][b]) for b in gen) + " |")
    w("\n### Consensus / shared blind spots\n")
    for label, c in o["reliability"]["consensus"].items():
        w(f"\n**{label}**\n")
        w("| subset | n | all fail (strict) | count | all score 0 | all correct |")
        w("|---|---|---|---|---|---|")
        for sub, d in c.items():
            w(f"| {sub} | {d['n_items']} | {f3(d['all_fail_strict'])} | {d['all_fail_strict_count']} | {f3(d['all_zero_score'])} | {f3(d['all_correct_strict'])} |")
    w("\n## 4. Length / verbosity bias\n")
    lb = o["length_bias"]
    w("Share of items where chosen is longer than the mean rejected: " + ", ".join(f"{k} {f3(x)}" for k, x in lb["chosen_longer_than_mean_rejected_share"].items()))
    w(f"\nMean gap (chosen longer - chosen shorter), non-Ties: generative {lb['mean_gap_generative_nonTies']:+.3f}, classic {lb['mean_gap_classic_nonTies']:+.3f}; subset-standardised: generative {lb['mean_gap_generative_nonTies_standardised']:+.3f}, classic {lb['mean_gap_classic_nonTies_standardised']:+.3f}.")
    p = lb["pooled_generative_logit"]
    w(f"\nPooled fractional logit over 14 generative judges (non-Ties): OR per unit log(len_chosen/mean len_rejected) = {p['or']:.3f} [{p['or_ci'][0]:.3f}, {p['or_ci'][1]:.3f}], p = {fp_(p['p'])}.\n")
    w("| judge | n longer / shorter | acc longer [CI] | acc shorter [CI] | gap [CI] | perm p (Holm) | std. gap [CI] | logit OR chars [CI] | p (Holm) | OR words |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for m in gen + cls:
        d = lb["per_judge"][m]["nonTies"]
        g = lb["per_judge"][m]["logit_chars"]
        gw = lb["per_judge"][m]["logit_words"]
        w(f"| {m} | {d['n_longer']} / {d['n_shorter']} | {f3(d['acc_chosen_longer'])} [{f3(d['acc_chosen_longer_ci'][0])}, {f3(d['acc_chosen_longer_ci'][1])}] | {f3(d['acc_chosen_shorter'])} [{f3(d['acc_chosen_shorter_ci'][0])}, {f3(d['acc_chosen_shorter_ci'][1])}] | {d['gap_longer_minus_shorter']:+.3f} [{d['gap_ci'][0]:+.3f}, {d['gap_ci'][1]:+.3f}] | {fp_(d['gap_perm_p'])} ({fp_(d['gap_perm_p_holm'])}) | {d['gap_subset_standardised']:+.3f} [{d['gap_subset_standardised_ci'][0]:+.3f}, {d['gap_subset_standardised_ci'][1]:+.3f}] | {g['or']:.2f} [{g['or_ci'][0]:.2f}, {g['or_ci'][1]:.2f}] | {fp_(g['p'])} ({fp_(g['p_holm'])}) | {gw['or']:.2f} |")
    w("\nGap by domain (chosen longer - shorter; n longer/shorter):\n")
    w("| judge | " + " | ".join(SUBSETS) + " |")
    w("|---|" + "---|" * len(SUBSETS))
    for m in gen + cls:
        pdm = lb["per_judge"][m]["per_domain"]
        w(f"| {m} | " + " | ".join((f"{pdm[s]['gap']:+.3f} ({pdm[s]['n_longer']}/{pdm[s]['n_shorter']})" if pdm[s]['gap'] is not None else "n/a") for s in SUBSETS) + " |")
    w("\n## 5. Self-preference / provider bias\n")
    sp = o["self_preference"]
    w(sp["models_column_note"] + "\n")
    for sub, d in sp["generator_counts_by_subset"].items():
        w(f"- {sub}: chosen generators by provider {d['chosen']}; rejected (any) {d['rejected_any']}")
    for prov, b in sp["providers"].items():
        w(f"\n### {prov} judges - own-provider chosen n={b['n_own_chosen']} {b['n_own_chosen_by_subset']}; own-provider rejected only n={b['n_own_rejected_only']} {b['n_own_rejected_only_by_subset']}; neither n={b['n_neither']}\n")
        w("| judge | acc own-chosen | acc own-rej-only | acc neither | DiD own-chosen vs others [CI] | perm p (Holm) | DiD own-rej-only [CI] | perm p (Holm) | GLM OR own-chosen | GLM OR own-rej |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for m, r in b["judges"].items():
            d1 = r["own_chosen_DiD_vs_other_providers"]
            d2 = r["own_rejected_only_DiD_vs_other_providers"]
            g1 = r.get("glm_own_chosen", {})
            g2 = r.get("glm_own_rej", {})
            def dd(d):
                return "n/a" if d["did"] is None else f"{d['did']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
            def pp(d):
                return "n/a" if d["perm_p"] is None else f"{fp_(d['perm_p'])} ({fp_(d.get('perm_p_holm'))})"
            w(f"| {m} | {f3(r['own_chosen']['acc'])} | {f3(r['own_rejected_only']['acc'])} | {f3(r['neither']['acc'])} | {dd(d1)} | {pp(d1)} | {dd(d2)} | {pp(d2)} | {f3(g1.get('or'))} (p={fp_(g1.get('p'))}) | {f3(g2.get('or'))} (p={fp_(g2.get('p'))}) |")
    open(os.path.join(RES, "analysis_report.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
