#!/usr/bin/env python3
"""
Runner de experimentos — A terceira fase do grokking no organismo de ~12K parâmetros.

Implementa o protocolo definido em PROTOCOLO.md e produz JSON compatível com
experiments/schema-run.json:
  - Transformer estilo Llama (~12K parâmetros: d_model=16, n_layers=2, n_heads=4,
    RMSNorm, SwiGLU) sobre soma modular (a + b) mod p (p em {47, 97}).
  - Controle numérico determinístico: OMP_NUM_THREADS=1, MKL_NUM_THREADS=1,
    torch.set_num_threads(1), seeds fixas.
  - Logger a cada eval_every passos dos 4 sinais principais + norma L2:
      1. acc_train, acc_test (domínio completo p*p)
      2. H_tilde: entropia espectral normalizada da covariância da representação final
      3. A_fourier_emb: fração de energia nas top-k frequências DFT do embedding
      4. A_fourier_logit: fração de energia nas top-k frequências DFT do mapa de logits
      5. l2: norma L2 global dos parâmetros
  - Detecção de grokking (acc_test >= 0.90 e acc_train >= 0.99) e terceira fase
    (após grok, acc_test < 0.50 com acc_train >= 0.99 por 2 avaliações seguidas).
  - Suporte ao braço pareado de congelamento pós-grok (--freeze-post-grok) de
    embedding + unembed a partir do checkpoint do primeiro grok.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Controle numérico obrigatório (antes de qualquer operação BLAS/Torch)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class LlamaBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # (B, T, H, D)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Máscara causal para sequência [a, b, '=']
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(out)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class TinyLlamaModular(nn.Module):
    """Transformer estilo Llama ~12K parâmetros para (a + b) mod p."""

    def __init__(self, p: int, d_model: int = 16, n_layers: int = 2, n_heads: int = 4, d_ff: int = 48) -> None:
        super().__init__()
        self.p = p
        self.d_model = d_model
        # Vocabulário: 0..p-1 mais token '=' em p
        self.tok_emb = nn.Embedding(p + 1, d_model)
        self.pos_emb = nn.Embedding(3, d_model)
        self.blocks = nn.ModuleList([LlamaBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.unembed = nn.Linear(d_model, p, bias=False)

    def forward(self, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        h_last = self.norm_f(x[:, -1, :])
        logits = self.unembed(h_last)
        return logits, h_last


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_modular_dataset(p: int, train_frac: float, seed: int, device: torch.device):
    """Gera a grade completa p x p para (a + b) mod p e divide em treino/teste."""
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    eq = torch.full_like(a, p)
    x_all = torch.stack([a, b, eq], dim=1)  # (p*p, 3)
    y_all = (a + b) % p

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(p * p, generator=g)
    n_train = int(round(train_frac * p * p))
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]

    return (
        x_all.to(device),
        y_all.to(device),
        train_idx.to(device),
        test_idx.to(device),
    )


@torch.no_grad()
def compute_spectral_entropy(h: torch.Tensor) -> float:
    """
    Entropia espectral normalizada H_tilde da covariância da representação final
    (arXiv:2604.13123): H_tilde = -sum(p_i log p_i) / log(d), onde p_i são os
    autovalores normalizados da matriz de covariância centrada.
    """
    hc = h.float() - h.float().mean(dim=0, keepdim=True)
    cov = (hc.T @ hc) / max(hc.shape[0] - 1, 1)
    eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0)
    total = float(eigvals.sum().item())
    if total <= 1e-12:
        return 0.0
    probs = eigvals / total
    probs = probs[probs > 1e-12]
    entropy = -float((probs * torch.log(probs)).sum().item())
    max_ent = math.log(h.shape[1])
    return float(entropy / max_ent) if max_ent > 0 else 0.0


@torch.no_grad()
def compute_fourier_embedding_amplitude(emb_weight: torch.Tensor, p: int, top_k: int = 5) -> float:
    """
    Fração de energia espectral nas top-k frequências não-DC (1..floor(p/2))
    da DFT ao longo dos tokens numéricos 0..p-1 do embedding.
    """
    w = emb_weight[:p].detach().cpu().float()  # (p, d)
    w = w - w.mean(dim=0, keepdim=True)
    spec = torch.fft.rfft(w, dim=0)  # (p//2 + 1, d)
    power_by_freq = (spec.abs() ** 2).sum(dim=1)[1:]  # exclui DC (freq 0)
    total = float(power_by_freq.sum().item())
    if total <= 1e-12:
        return 0.0
    k = min(top_k, power_by_freq.numel())
    topk_power = float(torch.topk(power_by_freq, k).values.sum().item())
    return topk_power / total


@torch.no_grad()
def compute_fourier_logit_amplitude(logits_grid: torch.Tensor, p: int, top_k: int = 5) -> float:
    """
    Fração de energia espectral no mapa de logits (p x p x p): mede concentração
    nas top-k frequências 1D ao longo da diagonal da soma modular (a + b) mod p,
    capturando o circuito periódico no mapa de saída (arXiv:2607.05104).
    """
    # logits_grid: (p*p, p) -> remodela para (p, p, p) em (a, b, c)
    g = logits_grid.detach().cpu().float().view(p, p, p)
    # Projeta pela classe correta esperada: média de logits(a, b, c) agrupada por s = (a+b) mod p
    s_idx = (torch.arange(p).unsqueeze(1) + torch.arange(p).unsqueeze(0)) % p  # (p, p)
    by_sum = torch.zeros(p, p, dtype=torch.float32)
    for s in range(p):
        mask = (s_idx == s)
        by_sum[s] = g[mask].mean(dim=0)
    by_sum = by_sum - by_sum.mean(dim=0, keepdim=True)
    spec = torch.fft.rfft(by_sum, dim=0)
    power_by_freq = (spec.abs() ** 2).sum(dim=1)[1:]
    total = float(power_by_freq.sum().item())
    if total <= 1e-12:
        return 0.0
    k = min(top_k, power_by_freq.numel())
    return float(torch.topk(power_by_freq, k).values.sum().item()) / total


@torch.no_grad()
def compute_weight_l2(model: nn.Module) -> float:
    sq = sum(float(param.detach().float().pow(2).sum().item()) for param in model.parameters())
    return math.sqrt(sq)


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def run_single(
    seed: int,
    weight_decay: float,
    p: int,
    train_frac: float,
    lr: float,
    passos_max: int,
    eval_every: int,
    device_name: str,
    freeze_post_grok: bool,
    out_dir: Path,
    d_model: int = 16,
    n_layers: int = 2,
    n_heads: int = 4,
    d_ff: int = 48,
) -> Dict[str, Any]:
    set_deterministic_seed(seed)
    device = torch.device(device_name)

    x_all, y_all, train_idx, test_idx = build_modular_dataset(p, train_frac, seed, device)
    x_train, y_train = x_all[train_idx], y_all[train_idx]

    model = TinyLlamaModular(p=p, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff).to(device)
    n_params = count_parameters(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))

    grok_passo: Optional[int] = None
    colapso_passo: Optional[int] = None
    low_test_streak = 0
    froze_now = False
    curva: List[Dict[str, Any]] = []
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for step in range(0, passos_max + 1):
        if step % eval_every == 0 or step == passos_max:
            model.eval()
            with torch.no_grad():
                logits_all, h_all = model(x_all)
                preds = logits_all.argmax(dim=-1)
                acc_train = float((preds[train_idx] == y_all[train_idx]).float().mean().item())
                acc_test = float((preds[test_idx] == y_all[test_idx]).float().mean().item())
                h_tilde = compute_spectral_entropy(h_all)
                a_f_emb = compute_fourier_embedding_amplitude(model.tok_emb.weight, p)
                a_f_logit = compute_fourier_logit_amplitude(logits_all, p)
                l2 = compute_weight_l2(model)

            curva.append({
                "passo": step,
                "acc_train": round(acc_train, 6),
                "acc_test": round(acc_test, 6),
                "H_tilde": round(h_tilde, 6),
                "A_fourier_emb": round(a_f_emb, 6),
                "A_fourier_logit": round(a_f_logit, 6),
                "l2": round(l2, 6),
            })

            if grok_passo is None and acc_test >= 0.90 and acc_train >= 0.99:
                grok_passo = step
                ckpt_path = ckpt_dir / f"grok_p{p}_wd{weight_decay}_s{seed}.pt"
                torch.save({"step": step, "model": model.state_dict()}, ckpt_path)
                if freeze_post_grok and not froze_now:
                    model.tok_emb.weight.requires_grad_(False)
                    model.unembed.weight.requires_grad_(False)
                    # Preserve AdamW moments and counters. None gradients skip decay.
                    model.tok_emb.weight.grad = None
                    model.unembed.weight.grad = None
                    frozen = (model.tok_emb.weight.detach().clone(), model.unembed.weight.detach().clone())
                    froze_now = True

            if grok_passo is not None and step > grok_passo:
                if acc_test < 0.50 and acc_train >= 0.99:
                    low_test_streak += 1
                    if low_test_streak >= 2 and colapso_passo is None:
                        colapso_passo = step
                        # Sem early stopping: continua ate passos_max para medir janela completa
                else:
                    low_test_streak = 0

        if step == passos_max:
            break

        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits_tr, _ = model(x_train)
        loss = F.cross_entropy(logits_tr, y_train)
        loss.backward()
        optimizer.step()

    if froze_now:
        assert torch.equal(frozen[0], model.tok_emb.weight)
        assert torch.equal(frozen[1], model.unembed.weight)
    elapsed = round(time.time() - t0, 2)
    result: Dict[str, Any] = {
        "seed": seed,
        "weight_decay": weight_decay,
        "p": p,
        "device": device_name,
        "num_threads": 1,
        "congelou_leitura": bool(freeze_post_grok and froze_now),
        "passos_max": passos_max,
        "grok_passo": grok_passo,
        "colapso_passo": colapso_passo,
        "n_params": n_params,
        "train_frac": train_frac,
        "lr": lr,
        "elapsed_s": elapsed,
        "curva": curva,
    }

    tag = "freeze" if freeze_post_grok else "base"
    out_file = out_dir / f"run_p{p}_wd{weight_decay}_s{seed}_{tag}.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Experimento — A terceira fase do grokking (Transformer ~12K)")
    ap.add_argument("--p", type=int, default=97, choices=[47, 97], help="Módulo primo p (padrão: 97)")
    ap.add_argument("--train-frac", type=float, default=0.3, help="Fração de treino (padrão: 0.3)")
    ap.add_argument("--lr", type=float, default=1e-3, help="Learning rate AdamW (padrão: 1e-3)")
    ap.add_argument("--wd", type=float, default=1.0, help="Weight decay (padrão: 1.0)")
    ap.add_argument("--seed", type=int, default=42, help="Seed única (padrão: 42)")
    ap.add_argument("--passos-max", type=int, default=2000000, help="Orçamento máximo de passos")
    ap.add_argument("--eval-every", type=int, default=250, help="Frequência de log dos sinais")
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps"], help="Dispositivo (cpu ou mps)")
    ap.add_argument("--freeze-post-grok", action="store_true", help="Braço pareado: congela embedding+unembed após grok")
    ap.add_argument("--out-dir", type=str, default="results", help="Pasta de saída")
    ap.add_argument("--smoke", action="store_true", help="Teste rápido de fumaça (p=47, 500 passos, eval a cada 100)")
    ap.add_argument("--sweep", action="store_true", help="Roda grade WD={0,0.1,1.0} x 30 seeds pré-listadas")
    return ap.parse_args()


PRESET_30_SEEDS = [
    101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
    201, 202, 203, 204, 205, 206, 207, 208, 209, 210,
    301, 302, 303, 304, 305, 306, 307, 308, 309, 310,
]


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        res = run_single(
            seed=args.seed,
            weight_decay=args.wd,
            p=47,
            train_frac=0.5,
            lr=args.lr,
            passos_max=500,
            eval_every=100,
            device_name=args.device,
            freeze_post_grok=args.freeze_post_grok,
            out_dir=out_dir,
        )
        print(
            f"[SMOKE OK] params={res['n_params']} | steps={res['passos_max']} | "
            f"elapsed={res['elapsed_s']}s | last={res['curva'][-1]}"
        )
        return

    if args.sweep:
        wds = [0.0, 0.1, 1.0]
        for wd in wds:
            for s in PRESET_30_SEEDS:
                res = run_single(
                    seed=s,
                    weight_decay=wd,
                    p=args.p,
                    train_frac=args.train_frac,
                    lr=args.lr,
                    passos_max=args.passos_max,
                    eval_every=args.eval_every,
                    device_name=args.device,
                    freeze_post_grok=args.freeze_post_grok,
                    out_dir=out_dir,
                )
                print(
                    f"[RUN] wd={wd} seed={s} grok={res['grok_passo']} "
                    f"colapso={res['colapso_passo']} elapsed={res['elapsed_s']}s",
                    flush=True,
                )
        return

    res = run_single(
        seed=args.seed,
        weight_decay=args.wd,
        p=args.p,
        train_frac=args.train_frac,
        lr=args.lr,
        passos_max=args.passos_max,
        eval_every=args.eval_every,
        device_name=args.device,
        freeze_post_grok=args.freeze_post_grok,
        out_dir=out_dir,
    )
    print(
        f"[DONE] params={res['n_params']} | grok={res['grok_passo']} | "
        f"colapso={res['colapso_passo']} | elapsed={res['elapsed_s']}s"
    )


if __name__ == "__main__":
    main()
