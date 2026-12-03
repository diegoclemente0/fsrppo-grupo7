#!/usr/bin/env python3
"""
Demo FSRPPO — Grupo 7
=====================

Demostración del paper:
  Wang, L. & Wang, X. (2024). "An adaptive financial trading strategy based on
  proximal policy optimization and financial signal representation".
  Engineering Applications of Artificial Intelligence, 138, 109365.

Usa los módulos del repositorio https://github.com/juandzambrano21/financial-trading-ppo
(CEESMDAN, ESMD, Hurst/MRS, ActorNetwork, CriticNetwork, PPOAgent) y agrega un
entorno de trading fiel a la sección 2.3 del paper (estado, acciones y
recompensa de la ecuación 11).

Subcomandos (correr desde la raíz del repositorio):
  python demo_grupo7/demo_fsrppo.py fsr       --csv data/AAPL.csv --date 2015-08-24
  python demo_grupo7/demo_fsrppo.py features  --csv data/AAPL.csv
  python demo_grupo7/demo_fsrppo.py train     --csv data/AAPL.csv --variant fsr
  python demo_grupo7/demo_fsrppo.py train     --csv data/AAPL.csv --variant raw
  python demo_grupo7/demo_fsrppo.py backtest  --csv data/AAPL.csv

En vez de --csv se puede usar --ticker AAPL (descarga con yfinance).
"""

import argparse
import json
import logging
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsrppo.signal_processing.ceesmdan import CEESMDAN  # noqa: E402
from fsrppo.signal_processing.hurst import hurst_exponent  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)

WINDOW = 50          # estado s_t = (p_{t-49}, ..., p_t)  -> R^50 (paper, sec. 2.3.1)
RF = 0.027855        # tasa libre de riesgo usada en el paper (Tabla 2)

# Parámetros de trading del paper (sec. 2.4.2)
INITIAL_CAPITAL = 10_000
T_MAX, T_MIN = 10_000, 1_000
TAX = 0.00015        # 0.015 %


# --------------------------------------------------------------------------- #
# Datos
# --------------------------------------------------------------------------- #
def load_prices(args) -> pd.Series:
    if args.csv:
        df = pd.read_csv(args.csv, parse_dates=["Date"]).set_index("Date")
    else:
        import yfinance as yf
        df = yf.download(args.ticker, start=args.start, end=args.end,
                         progress=False, auto_adjust=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
    col = "Adj Close" if "Adj Close" in df.columns else "Close"
    s = df[col].dropna().astype(float)
    return s.loc[args.start:args.end]


def tag(args) -> str:
    name = Path(args.csv).stem if args.csv else args.ticker
    return f"{name}_J{args.trials}"


# --------------------------------------------------------------------------- #
# Financial Signal Representation (FSR) = CEESMDAN + MRS (sec. 2.1.4)
# --------------------------------------------------------------------------- #
def fsr_window(window: np.ndarray, trials: int = 5, seed: int = 0, detail=False):
    """Aplica FSR a una ventana de 50 precios.

    1) normaliza (z-score) la ventana,
    2) la descompone en IMFs con CEESMDAN,
    3) calcula el exponente de Hurst (MRS) de cada componente,
    4) descarta las de memoria corta (H <= 0.5) y suma las de memoria larga.
    """
    z = (window - window.mean()) / (window.std() + 1e-8)
    imfs, residue = CEESMDAN(J=trials, seed=seed).decompose(z)
    comps = list(imfs) + [residue]
    H = [hurst_exponent(c, min_window=10) for c in comps]
    keep = [h > 0.5 for h in H]
    rep = np.sum([c for c, k in zip(comps, keep) if k], axis=0) if any(keep) \
        else np.zeros_like(z)
    if detail:
        return z, comps, H, keep, rep
    return rep.astype(np.float32)


def _fsr_job(a):
    i, w, trials = a
    return i, fsr_window(w, trials=trials, seed=i)


def compute_features(prices: pd.Series, trials: int, cache: Path, workers: int = 2):
    """Pre-calcula el estado FSR para cada día (se guarda en caché .npz)."""
    p = prices.values
    idx = list(range(WINDOW - 1, len(p)))
    done = {}
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        done = dict(zip(d["idx"].tolist(), d["feat"]))
    todo = [(i, p[i - WINDOW + 1:i + 1], trials) for i in idx if i not in done]
    print(f"FSR: {len(done)} ventanas en caché, {len(todo)} por calcular (J={trials})")
    t0 = time.time()
    with Pool(workers) as pool:
        for k, (i, f) in enumerate(pool.imap_unordered(_fsr_job, todo, chunksize=8)):
            done[i] = f
            if (k + 1) % 100 == 0:
                el = time.time() - t0
                print(f"  {k+1}/{len(todo)}  ({el/60:.1f} min, "
                      f"~{el/(k+1)*(len(todo)-k-1)/60:.1f} min restantes)", flush=True)
                np.savez(cache, idx=np.array(list(done)), feat=np.array(list(done.values())))
    np.savez(cache, idx=np.array(list(done)), feat=np.array(list(done.values())))
    return done


def raw_features(prices: pd.Series):
    """Variante sin FSR (ablación FSRPPO-I del paper): ventana z-score cruda."""
    p = prices.values
    out = {}
    for i in range(WINDOW - 1, len(p)):
        w = p[i - WINDOW + 1:i + 1]
        out[i] = ((w - w.mean()) / (w.std() + 1e-8)).astype(np.float32)
    return out


# --------------------------------------------------------------------------- #
# Entorno de trading del paper (sec. 2.3)
# --------------------------------------------------------------------------- #
class PaperTradingEnv:
    """Acción a_t = (a1, a2) ∈ [0,1]²
         a1 < 1/3 -> comprar | 1/3 <= a1 <= 2/3 -> mantener | a1 > 2/3 -> vender
         a2 -> monto = a2·(T_MAX − T_MIN) + T_MIN   (en el paper: a2·(max−min))
       Recompensa (ec. 11): ganancia de las acciones transadas + ganancia de la
       posición mantenida − comisión."""

    def __init__(self, prices: np.ndarray, feats: dict, start: int, end: int,
                 reward_scale: float = 1e-2):
        self.p, self.f = prices, feats
        self.start, self.end = max(start, WINDOW - 1), end
        self.scale = reward_scale

    def reset(self):
        self.t = self.start
        self.cash, self.shares = float(INITIAL_CAPITAL), 0
        self.history = [INITIAL_CAPITAL]
        self.trades = []
        return self.f[self.t]

    def value(self):
        return self.cash + self.shares * self.p[self.t]

    def step(self, action):
        a1, a2 = float(np.clip(action[0], 0, 1)), float(np.clip(action[1], 0, 1))
        p, p1 = self.p[self.t], self.p[self.t + 1]
        amount = a2 * (T_MAX - T_MIN) + T_MIN
        nu = self.shares
        if a1 < 1 / 3:                                   # comprar
            mu = int(min(self.cash // (p * (1 + TAX)), amount // p))
            r = (p1 - p) * mu + (p1 - p) * nu - TAX * p * mu
            self.cash -= mu * p * (1 + TAX)
            self.shares += mu
            if mu:
                self.trades.append((self.t, "buy", mu))
        elif a1 > 2 / 3:                                 # vender
            mu = int(min(nu, amount // p))
            r = -(p1 - p) * mu + (p1 - p) * (nu - mu) - TAX * p * mu
            self.cash += mu * p * (1 - TAX)
            self.shares -= mu
            if mu:
                self.trades.append((self.t, "sell", mu))
        else:                                            # mantener
            r = (p1 - p) * nu
        self.t += 1
        self.history.append(self.value())
        done = self.t >= self.end
        return self.f[self.t], r * self.scale, done


# --------------------------------------------------------------------------- #
# Métricas del paper (Tabla 2)
# --------------------------------------------------------------------------- #
def metrics(values) -> dict:
    v = np.asarray(values, dtype=float)
    T = len(v) - 1
    crr = v[-1] / v[0] - 1
    arr = (1 + crr) ** (250 / T) - 1
    r = np.diff(v) / v[:-1]
    avr = np.sqrt(250) * r.std(ddof=1)
    peak = np.maximum.accumulate(v)
    md = np.max((peak - v) / peak)
    dr = np.sqrt(250 / (T - 1) * np.sum(np.minimum(r - RF / 250, 0) ** 2))
    return dict(CRR=crr, ARR=arr, AVR=avr, MD=md,
                SPR=(arr - RF) / avr if avr else np.nan,
                CR=arr / md if md else np.nan,
                STR=(arr - RF) / dr if dr else np.nan)


def buy_and_hold(prices, start, end):
    p = prices[start:end + 1]
    n = int(INITIAL_CAPITAL // (p[0] * (1 + TAX)))
    cash = INITIAL_CAPITAL - n * p[0] * (1 + TAX)
    return cash + n * p


def macd_strategy(prices, start, end, fast=12, slow=26, sig=9):
    s = pd.Series(prices)
    macd = s.ewm(span=fast).mean() - s.ewm(span=slow).mean()
    signal = macd.ewm(span=sig).mean()
    cash, n, vals = float(INITIAL_CAPITAL), 0, []
    for t in range(start, end + 1):
        p = prices[t]
        if macd[t] > signal[t] and n == 0:
            n = int(cash // (p * (1 + TAX))); cash -= n * p * (1 + TAX)
        elif macd[t] < signal[t] and n > 0:
            cash += n * p * (1 - TAX); n = 0
        vals.append(cash + n * p)
    return np.array(vals)


# --------------------------------------------------------------------------- #
# Agente PPO del repositorio (con 2 ajustes, ver README_DEMO.md)
# --------------------------------------------------------------------------- #
def make_agent(lr, epochs, batch):
    import torch
    from fsrppo.core.ppo_agent import PPOAgent, ExperienceBuffer
    torch.set_num_threads(1)   # redes pequeñas: 1 hilo es más rápido en CPU

    class SequentialBuffer(ExperienceBuffer):
        """FIX: el buffer original entrega transiciones en orden aleatorio y
        GAE se calcula recorriéndolas 'hacia atrás' como si fueran una
        trayectoria. Aquí se entregan en orden temporal (on-policy)."""
        def get_batch(self, batch_size):
            out = {"states": [], "actions": [], "rewards": [], "next_states": [],
                   "dones": [], "log_probs": []}
            for e in self.buffer:
                out["states"].append(e["state"]); out["actions"].append(e["action"])
                out["rewards"].append(e["reward"]); out["next_states"].append(e["next_state"])
                out["dones"].append(e["done"]); out["log_probs"].append(e["log_prob"])
            return {k: np.array(v) for k, v in out.items()}

    agent = PPOAgent(state_dim=WINDOW, action_dim=2, lr=lr, gamma=0.99,
                     gae_lambda=1.0, clip_epsilon=0.2, entropy_coef=0.01,
                     n_epochs=epochs, batch_size=batch, buffer_size=10_000,
                     device="cpu")
    agent.buffer = SequentialBuffer(10_000)

    # FIX: en modo determinista el repo usa la salida sigmoide p, pero al
    # entrenar muestrea de Beta(2p+1, 3-2p), cuya media es (2p+1)/4.
    # Evaluar con p ejecuta una política distinta a la entrenada; usamos la
    # media de la Beta, que es la acción "esperada" de la política aprendida.
    orig_get_action = agent.get_action

    def get_action(state, deterministic=False):
        if not deterministic:
            return orig_get_action(state, deterministic=False)
        with torch.no_grad():
            pr = agent.actor(torch.FloatTensor(state).unsqueeze(0))[0].numpy()
        return (2 * pr + 1) / 4, 0.0

    agent.get_action = get_action
    return agent


def split_indices(prices: pd.Series, test_start: str):
    t0 = int(np.searchsorted(prices.index, pd.Timestamp(test_start)))
    return WINDOW - 1, t0, len(prices) - 1


def run_policy(agent, env, deterministic=True):
    s = env.reset(); done = False
    while not done:
        a, _ = agent.get_action(s, deterministic=deterministic)
        s, _, done = env.step(a)
    return np.array(env.history), env.trades


def cmd_train(args):
    import torch
    prices = load_prices(args)
    tr0, te0, te1 = split_indices(prices, args.test_start)
    if args.variant == "fsr":
        feats = compute_features(prices, args.trials, OUT / f"fsr_{tag(args)}.npz",
                                 args.workers)
    else:
        feats = raw_features(prices)
    p = prices.values
    # FIX (validación sin fuga): el 80 % inicial se usa para entrenar y el 20 %
    # final SOLO para elegir el mejor modelo. Antes el entorno de entrenamiento
    # llegaba hasta te0-1 e incluía esos mismos datos de validación.
    val0 = tr0 + int(0.8 * (te0 - tr0))          # primer día de validación
    log = []
    for seed in range(args.seeds):
        np.random.seed(seed); torch.manual_seed(seed)
        agent = make_agent(args.lr, args.ppo_epochs, 64)
        env = PaperTradingEnv(p, feats, tr0, val0 - 1)
        best, best_state = -np.inf, None
        for it in range(args.iterations):
            s = env.reset(); done = False
            while not done:
                a, lp = agent.get_action(s)
                s2, r, done = env.step(a)
                agent.store_experience(s, a, r, s2, done, lp)
                s = s2
                if len(agent.buffer) >= args.rollout or done:   # actualización PPO
                    stats = agent.update(); agent.buffer.clear()
            train_val = env.history[-1]
            # validación: política determinista en el último 20 % del train
            val_env = PaperTradingEnv(p, feats, val0, te0 - 1)
            val_hist, _ = run_policy(agent, val_env)
            score = metrics(val_hist)["SPR"]
            if score > best:
                best = score
                best_state = {k: v.clone() for k, v in agent.actor.state_dict().items()}
            print(f"[{args.variant} seed {seed}] iter {it+1:3d}  "
                  f"valor final train={train_val:9.0f}  Sharpe val={score:6.3f}  "
                  f"actor_loss={stats.get('actor_loss', 0):.4f}", flush=True)
            log.append(dict(variant=args.variant, seed=seed, it=it + 1,
                            train_value=train_val, val_sharpe=score))
        agent.actor.load_state_dict(best_state)
        torch.save(agent.actor.state_dict(), OUT / f"actor_{args.variant}_{tag(args)}_s{seed}.pt")
    pd.DataFrame(log).to_csv(OUT / f"trainlog_{args.variant}_{tag(args)}.csv", index=False)


def cmd_backtest(args):
    import torch
    import matplotlib.pyplot as plt
    prices = load_prices(args)
    _, te0, te1 = split_indices(prices, args.test_start)
    p = prices.values
    curves, rows, trades = {}, [], {}
    feats_all = {"fsr": compute_features(prices, args.trials, OUT / f"fsr_{tag(args)}.npz"),
                 "raw": raw_features(prices)}
    label = {"fsr": "FSRPPO (con FSR)", "raw": "PPO sin FSR (FSRPPO-I)"}
    for variant in ("fsr", "raw"):
        files = sorted(OUT.glob(f"actor_{variant}_{tag(args)}_s*.pt"))
        res = []
        for f in files:
            agent = make_agent(1e-4, 1, 64)
            agent.actor.load_state_dict(torch.load(f))
            env = PaperTradingEnv(p, feats_all[variant], te0, te1)
            hist, tr = run_policy(agent, env)
            res.append((metrics(hist)["CRR"], hist, tr, metrics(hist)))
        if not res:
            continue
        for crr, hist, tr, m in res:
            rows.append(dict(estrategia=label[variant], semilla=str(len(rows)), **m))
        res.sort(key=lambda x: x[0])
        med = res[len(res) // 2]           # curva mediana (el paper muestra la 5.ª de 10)
        curves[label[variant]] = med[1]; trades[label[variant]] = med[2]
    curves["Buy & Hold"] = buy_and_hold(p, te0, te1)
    curves["MACD(12,26,9)"] = macd_strategy(p, te0, te1)
    for k in ("Buy & Hold", "MACD(12,26,9)"):
        rows.append(dict(estrategia=k, semilla="-", **metrics(curves[k])))
    df = pd.DataFrame(rows)
    summary = df.groupby("estrategia", sort=False)[["CRR", "ARR", "AVR", "MD", "SPR", "CR", "STR"]].mean()
    pd.set_option("display.float_format", lambda x: f"{x:8.4f}"); pd.set_option("display.width", 200)
    print("\nResultados en el período de prueba (promedio de semillas):")
    print(summary)
    summary.to_csv(OUT / f"backtest_{tag(args)}.csv")
    json.dump({k: [float(x) for x in v] for k, v in curves.items()},
              open(OUT / f"curves_{tag(args)}.json", "w"))
    json.dump({k: [(int(t), a, int(n)) for t, a, n in v] for k, v in trades.items()},
              open(OUT / f"trades_{tag(args)}.json", "w"))
    dates = prices.index[te0:te1 + 1]
    fig, ax = plt.subplots(figsize=(11, 5))
    for k, v in curves.items():
        ax.plot(dates, v, label=k, lw=2 if "FSRPPO" in k else 1.3)
    ax.set_title("Valor del portafolio en el período de prueba (capital inicial 10.000)")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / f"backtest_{tag(args)}.png", dpi=150)
    print(f"\nGráfico guardado en {OUT / f'backtest_{tag(args)}.png'}")


def cmd_fsr(args):
    import matplotlib.pyplot as plt
    prices = load_prices(args)
    i = int(np.searchsorted(prices.index, pd.Timestamp(args.date)))
    w = prices.values[i - WINDOW + 1:i + 1]
    t0 = time.time()
    z, comps, H, keep, rep = fsr_window(w, trials=args.trials, detail=True)
    print(f"Ventana de 50 días que termina el {prices.index[i].date()} "
          f"(CEESMDAN con J={args.trials}: {time.time()-t0:.1f} s)")
    for k, (c, h, kp) in enumerate(zip(comps, H, keep)):
        name = f"IMF{k+1}" if k < len(comps) - 1 else "Residuo"
        print(f"  {name:8s} H = {h:.3f}  ->  {'memoria LARGA: se conserva' if kp else 'memoria corta: ruido, se elimina'}")
    n = len(comps)
    fig, axes = plt.subplots(n + 1, 1, figsize=(9, 1.7 * (n + 1)), sharex=True)
    for k, (c, h, kp) in enumerate(zip(comps, H, keep)):
        name = f"IMF{k+1}" if k < n - 1 else "Residuo"
        axes[k].plot(c, color="#1b7f5a" if kp else "#c0392b")
        axes[k].set_ylabel(name); axes[k].set_title(
            f"H = {h:.2f}  ({'se conserva' if kp else 'se elimina'})", fontsize=9, loc="right")
    axes[-1].plot(z, color="#999", label="precio normalizado")
    axes[-1].plot(rep, color="#1b7f5a", lw=2, label="representación FSR")
    axes[-1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fsr_ventana.png", dpi=150)
    print(f"Gráfico guardado en {OUT / 'fsr_ventana.png'}")


def pin_cpus(n_cores: int):
    """Limita el proceso (y los hijos del Pool, que heredan la afinidad) a los
    primeros `n_cores` núcleos físicos. Supone SMT de 2 hilos con hilos hermanos
    consecutivos (0-1, 2-3, ...), que es lo habitual en Windows. Solo Windows."""
    import os
    if n_cores <= 0 or os.name != "nt" or (os.cpu_count() or 0) < 2 * n_cores:
        return
    import ctypes
    from ctypes import wintypes
    mask = (1 << (2 * n_cores)) - 1          # 3 núcleos -> 0b111111 (hilos 0-5)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # Declarar tipos es imprescindible: por defecto ctypes trunca el HANDLE a
    # 32 bits y la llamada falla en silencio.
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    k32.SetProcessAffinityMask.restype = wintypes.BOOL
    if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), mask):
        print(f"AVISO: no se pudo fijar la afinidad de CPU (error {ctypes.get_last_error()})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fsr", "features", "train", "backtest"])
    ap.add_argument("--csv"); ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--start", default="2008-01-01"); ap.add_argument("--end", default="2022-12-31")
    ap.add_argument("--test-start", default="2015-01-01")
    ap.add_argument("--trials", type=int, default=5, help="J de CEESMDAN")
    ap.add_argument("--date", default="2015-08-24", help="fin de la ventana (subcomando fsr)")
    ap.add_argument("--variant", choices=["fsr", "raw"], default="fsr")
    ap.add_argument("--iterations", type=int, default=40)
    ap.add_argument("--rollout", type=int, default=256, help="pasos por actualización PPO")
    ap.add_argument("--ppo-epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2,
                    help="procesos en paralelo para el cálculo FSR")
    ap.add_argument("--cores", type=int, default=0,
                    help="núcleos físicos a usar (afinidad de CPU, solo Windows); 0 = sin límite")
    args = ap.parse_args()
    pin_cpus(args.cores)
    if args.cmd == "fsr":
        cmd_fsr(args)
    elif args.cmd == "features":
        compute_features(load_prices(args), args.trials, OUT / f"fsr_{tag(args)}.npz", args.workers)
    elif args.cmd == "train":
        cmd_train(args)
    else:
        cmd_backtest(args)


if __name__ == "__main__":
    main()
