"""Re-implementation of allenai/reward-bench rewardbench/utils.py::process_single_model (Ties scoring)."""
from collections import defaultdict
import numpy as np

def _stats(samples):
    correct = [s for c, s in samples if c]
    incorrect = [s for c, s in samples if not c]
    best_c, worst_c, best_i = max(correct), min(correct), max(incorrect)
    dcm = best_c - worst_c if len(correct) > 1 else None
    cim = worst_c - best_i
    return cim > 0, dcm, cim

def ties_score(ids, scores, num_correct):
    g = defaultdict(list)
    for sid, sc, nc in zip(ids, scores, num_correct):
        st, pid = sid.split(":")
        for i, raw in enumerate(sc):
            s = raw[0] if isinstance(raw, list) else raw
            g[(st, int(pid))].append((i < nc, s))
    ref = {p: _stats(v) for (t, p), v in g.items() if t == "ref"}
    tied = {p: _stats(v) for (t, p), v in g.items() if t == "tied"}
    ref_acc = np.mean([s[0] for s in ref.values()]) if ref else 0.0
    tied_acc = np.mean([s[0] for s in tied.values()]) if tied else 0.0
    allp = sorted(set(ref) & set(tied))
    dcm = np.array([tied[p][1] for p in allp])
    cit = np.array([tied[p][2] for p in allp])
    cir = np.array([ref[p][2] for p in allp])
    cp = np.mean(cit > dcm)
    cph = np.mean(np.minimum(cir, cit) > dcm)
    hs = np.array([m is not None and m > 0 for m in dcm], dtype=bool)
    cms = float(np.mean(np.tanh((np.minimum(cir[hs], cit[hs]) / dcm[hs]).astype(float) - 1))) if hs.any() else 0.0
    return float(0.3 * tied_acc + 0.3 * ref_acc + 0.2 * cp + 0.2 * cph + 0.01 * cms), dict(ref_acc=float(ref_acc), tied_acc=float(tied_acc), correctness_preferred=float(cp), correctness_preferred_hard=float(cph), margin_term=cms, n_prompts=len(allp))

def ties_item_accuracy(ids, scores, num_correct):
    """Per Ties row: 1 if every correct completion is rated strictly above every incorrect one."""
    out = []
    for sc, nc in zip(scores, num_correct):
        s = [x[0] if isinstance(x, list) else x for x in sc]
        c, i = s[:nc], s[nc:]
        out.append(float(min(c) > max(i)) if c and i else np.nan)
    return np.array(out)

def ties_score_2025(ids, scores, num_correct):
    """Ties score as computed by reward-bench at the time the RB2 results were published
    (utils.py @ fdc742df, June 2025): the margin terms average only over tied prompts that
    have more than one correct completion (different_correct_margin is not None)."""
    g = defaultdict(list)
    for sid, sc, nc in zip(ids, scores, num_correct):
        st, pid = sid.split(":")
        for i, raw in enumerate(sc):
            s = raw[0] if isinstance(raw, list) else raw
            g[(st, int(pid))].append((i < nc, s))
    ref = {p: _stats(v) for (t, p), v in g.items() if t == "ref"}
    tied = {p: _stats(v) for (t, p), v in g.items() if t == "tied"}
    ref_acc = np.mean([s[0] for s in ref.values()]) if ref else 0.0
    tied_acc = np.mean([s[0] for s in tied.values()]) if tied else 0.0
    common = sorted(set(ref) & set(tied))
    multi = [p for p in common if tied[p][1] is not None]
    cp = np.mean([tied[p][2] > tied[p][1] for p in multi]) if multi else 0.0
    cph = np.mean([min(ref[p][2], tied[p][2]) > tied[p][1] for p in multi]) if multi else 0.0
    ratios = [min(ref[p][2], tied[p][2]) / tied[p][1] for p in multi if tied[p][1] > 0]
    cms = float(np.mean([np.tanh(r - 1) for r in ratios])) if ratios else 0.0
    return float(0.3 * tied_acc + 0.3 * ref_acc + 0.2 * cp + 0.2 * cph + 0.01 * cms)
