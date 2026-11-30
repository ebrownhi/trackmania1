"""Round-4 item 4: extend Prop 2.1 (pure integrator x_{t+1} = x_t - g u_{t-d}) to an open-loop pole a,

    x_{t+1} = a x_t - g u_{t-d},   u_t = x_t   ->   characteristic polynomial  z^{d+1} - a z^d + g = 0.

For each a it finds, over a fine grid of gains g > 0, the smallest achievable spectral radius at each delay d, and the
largest d for which some gain stabilizes the loop (spectral radius < 1). Prop 2.1 is the a = 1 column:
g_crit(d) = 2 sin(pi / (2(2d+1))), so every delay is stabilizable by lowering the gain.

    python theory_sim/delay_margin_open_loop_pole.py   (writes results/theory_sim_rerun/delay_margin_open_loop_pole.json)
"""

from __future__ import annotations

import json
import os

import numpy as np

A_GRID = [0.90, 0.95, 0.99, 1.00, 1.01, 1.02, 1.05, 1.10, 1.20, 1.50]
D_MAX = 60
G_GRID = np.concatenate([np.geomspace(1e-4, 0.05, 200), np.linspace(0.05, 3.0, 600)])


def spectral_radius(a: float, g: float, d: int) -> float:
    # z^{d+1} - a z^d + 0 ... + g = 0
    coeffs = np.zeros(d + 2)
    coeffs[0], coeffs[1], coeffs[-1] = 1.0, -a, g
    return float(np.max(np.abs(np.roots(coeffs))))


def main():
    out = {"a_grid": A_GRID, "d_max": D_MAX, "results": {}}
    for a in A_GRID:
        best_rho, best_g = [], []
        for d in range(D_MAX + 1):
            rhos = np.array([spectral_radius(a, g, d) for g in G_GRID])
            i = int(np.argmin(rhos))
            best_rho.append(float(rhos[i]))
            best_g.append(float(G_GRID[i]))
        stable = [d for d in range(D_MAX + 1) if best_rho[d] < 1.0]
        max_d = max(stable) if stable and stable == list(range(len(stable))) else (max(stable) if stable else None)
        out["results"][str(a)] = {"max_stabilizable_delay_ticks": max_d, "best_spectral_radius": best_rho,
                                  "best_gain": best_g}
        print(f"a = {a:4.2f}: largest stabilizable delay d = {max_d if max_d is not None else 'none'}"
              f"{'+' if max_d == D_MAX else ''} ticks; best spectral radius at d = 0/5/10/30: "
              + "/".join(f"{best_rho[d]:.3f}" for d in (0, 5, 10, 30)))
    # Prop 2.1 check at a = 1: the stabilizing gain range shrinks like g_crit(d).
    g_crit = [2 * np.sin(np.pi / (2 * (2 * d + 1))) for d in range(6)]
    print("Prop 2.1 g_crit(d), d = 0..5:", np.round(g_crit, 4).tolist())
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "theory_sim_rerun",
                        "delay_margin_open_loop_pole.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
