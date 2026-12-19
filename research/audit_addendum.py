#!/usr/bin/env python3
"""
Itération 13 — Addendum de vérification (autocritique Phase 6) :
1. Ratio BSGS standard / BSGS plié NON apparié (tirages d indépendants) à N = 32 768.
2. Coût exact du BSGS plié centré Q' ± i(2m+1)G à N = 8 192.
Sortie brute : research/audit_addendum_results.json
"""

from __future__ import annotations
import json
import random
import statistics
from pathlib import Path


def main() -> None:
    rng = random.Random(20261399)
    N_mc = 32768

    def unpaired_ratio(m_std: int, m_fld: int, W_f: int, trials: int = 10, reps: int = 20_000) -> dict:
        ge = 0
        rs = []
        for _ in range(reps):
            s = sum(m_std + (rng.randrange(N_mc) // m_std) + 1 for _ in range(trials))
            f = sum(m_fld + (rng.randrange(N_mc) // W_f) + 1 for _ in range(trials))
            r = s / f
            rs.append(r)
            if r >= 1.500:
                ge += 1
        rs.sort()
        return {
            "mean_ratio": round(statistics.mean(rs), 4),
            "std_ratio": round(statistics.stdev(rs), 4),
            "prob_ratio_ge_1.500": round(ge / reps, 4),
            "p05_p95": [round(rs[int(0.05 * reps)], 4), round(rs[int(0.95 * reps)], 4)],
        }

    centered = {}
    for m in (64, 45):
        W = 2 * m + 1
        costs = []
        for d in range(-4096, 4096):
            if abs(d) <= m:
                g = 1
            else:
                i = (abs(d) - m + W - 1) // W
                g = 1 + 2 * i  # pire cas d'une paire ±iWG (i=0 compte 1)
            costs.append(m + g)
        centered[f"m={m}"] = {
            "W": W,
            "mean": round(statistics.mean(costs), 2),
            "max": max(costs),
        }

    out = {
        "seed": 20261399,
        "N_mc": N_mc,
        "trials_per_block": 10,
        "reps": 20_000,
        "unpaired_wc_vs_wc_m181_vs_m128": unpaired_ratio(181, 128, 257),
        "unpaired_avg_vs_avg_m128_vs_m90": unpaired_ratio(128, 90, 181),
        "unpaired_std_wc_vs_fld_avg_m181_vs_m90": unpaired_ratio(181, 90, 181),
        "centered_pm_iWG_N8192": centered,
    }
    p = Path("research/audit_addendum_results.json")
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
