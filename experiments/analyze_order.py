#!/usr/bin/env python3
"""
Análise pré-registrada da ordem temporal (H2, H3) com bootstrap nas sementes.

Lê os JSONs produzidos por run_third_phase.py e calcula, para cada semente que
grokkou e entrou na terceira fase:
  - t_H: primeiro passo pós-grok em que H_tilde sobe acima de 0.61
  - t_F_logit: primeiro passo pós-grok em que A_fourier_logit cai abaixo de 50% do pico pós-grok
  - t_colapso: passo da queda de teste (< 0.50 com treino >= 0.99)
  - Diferenças (t_colapso - t_H) e (t_colapso - t_F_logit) com IC 95% por bootstrap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def extract_times(run: Dict[str, Any]) -> Dict[str, Optional[int]]:
    grok = run.get("grok_passo")
    colapso = run.get("colapso_passo")
    curva = run.get("curva") or []
    if grok is None:
        return {"grok": None, "t_H": None, "t_F_logit": None, "colapso": colapso}

    post = [pt for pt in curva if pt["passo"] >= grok]
    t_H: Optional[int] = None
    for pt in post:
        if pt.get("H_tilde") is not None and pt["H_tilde"] > 0.61:
            t_H = pt["passo"]
            break

    peak_f = max((pt.get("A_fourier_logit") or 0.0) for pt in post) if post else 0.0
    t_F_logit: Optional[int] = None
    if peak_f > 0:
        for pt in post:
            val = pt.get("A_fourier_logit")
            if val is not None and val < 0.5 * peak_f:
                t_F_logit = pt["passo"]
                break

    return {"grok": grok, "t_H": t_H, "t_F_logit": t_F_logit, "colapso": colapso}


def bootstrap_ci(diffs: List[float], n_boot: int = 2000, seed: int = 2026) -> Dict[str, Any]:
    if not diffs:
        return {"n": 0, "median": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    arr = np.array(diffs, dtype=float)
    meds = [float(np.median(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return {"n": len(diffs), "median": float(np.median(arr)), "ci95": [float(lo), float(hi)]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Analisa ordem temporal dos sinais pós-grok")
    ap.add_argument("results_dir", type=str, help="Diretório com run_*.json")
    args = ap.parse_args()

    files = sorted(Path(args.results_dir).glob("run_*.json"))
    n_total = len(files)
    n_grok = 0
    n_colapso = 0
    lead_H: List[float] = []
    lead_F: List[float] = []

    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        times = extract_times(data)
        if times["grok"] is not None:
            n_grok += 1
        if times["colapso"] is not None:
            n_colapso += 1
            if times["t_H"] is not None:
                lead_H.append(float(times["colapso"] - times["t_H"]))
            if times["t_F_logit"] is not None:
                lead_F.append(float(times["colapso"] - times["t_F_logit"]))

    summary = {
        "n_runs": n_total,
        "n_grok": n_grok,
        "n_colapso": n_colapso,
        "lead_H_before_collapse": bootstrap_ci(lead_H),
        "lead_Fourier_logit_before_collapse": bootstrap_ci(lead_F),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
