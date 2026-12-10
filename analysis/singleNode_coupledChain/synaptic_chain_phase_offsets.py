"""Simulate synaptic chains, measure phase offsets, and plot them."""
# Analyzes the synaptic chain and generates Figure 4A.

from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(exist_ok=True)
SETTLING_S, RECORDING_S, PHASE_GUARD_S = 2.0, 40.0, 2.0
TIMING_METADATA = dict(t_trans=SETTLING_S, t_rec=RECORDING_S,
                       t_total=SETTLING_S + RECORDING_S)

import numpy as np
from scipy.signal import hilbert
import matplotlib.pyplot as plt


C = 135
C1, C2, C3, C4 = C * 1.0, C * 0.8, C * 0.25, C * 0.25
e0, v0 = 2.5, 6.0
R_MS = 0.56

CONFIGS = {
    'slow': dict(A=7.0, B=15.0, a=100.0, b=50.0, ad=50.0,
                 alpha=0.40, beta=0.25, p_head=2.4),
    'fast': dict(A=5.6, B=21.0, a=80.0, b=70.0, ad=90.0,
                 alpha=0.55, beta=0.35, p_head=2.0),
}

N = 20
L = 40.0
EDR_LAMBDA = 0.3
DELTAS = np.arange(-10, 11, 2)

dt = 1e-3
downsamp = 10
teq = SETTLING_S
tmax = RECORDING_S
GUARD = PHASE_GUARD_S

x_pos = np.linspace(0.0, L, N)
Dmat = np.abs(x_pos[:, None] - x_pos[None, :])
K = np.exp(-EDR_LAMBDA * Dmat)
np.fill_diagonal(K, 0.0)
K = K / K.sum(axis=1, keepdims=True)


def sigmoid(v, r):
    return (2.0 * e0) / (1.0 + np.exp(r * (v0 - v)))


def integrate(cfg, p, M):
    A, B = cfg['A'], cfg['B']
    a, b, ad = cfg['a'], cfg['b'], cfg['ad']
    alpha, beta = cfg['alpha'], cfg['beta']
    r = R_MS
    n = p.size

    rng = np.random.default_rng(0)
    x0, x1, x2, x3, y0, y1, y2, y3 = rng.uniform(-1, 1, size=(8, 1)) * np.ones((8, n))

    n_eq, n_run = int(teq / dt), int(tmax / dt)
    n_rec = n_run // downsamp
    fieldact = np.zeros((n_rec, n))

    k = 0
    for i in range(n_eq + n_run):
        vp = C2 * x1 - C4 * x2 + C * alpha * x3
        sp = sigmoid(vp, r)
        se = sigmoid(C1 * x0 - C * beta * x2, r)
        si = sigmoid(C3 * x0, r)
        z = M @ sp

        dy0 = A * a * sp - 2 * a * y0 - a**2 * x0
        dy1 = A * a * (p + se) - 2 * a * y1 - a**2 * x1
        dy2 = B * b * si - 2 * b * y2 - b**2 * x2
        dy3 = A * ad * z - 2 * ad * y3 - ad**2 * x3
        x0 += dt * y0
        x1 += dt * y1
        x2 += dt * y2
        x3 += dt * y3
        y0 += dt * dy0
        y1 += dt * dy1
        y2 += dt * dy2
        y3 += dt * dy3

        j = i - n_eq
        if j >= 0 and (j % downsamp) == 0 and k < n_rec:
            fieldact[k] = C2 * x1 - C4 * x2 + C * alpha * x3
            k += 1
    return fieldact


fs = 1.0 / (dt * downsamp)
g0, g1 = int(GUARD * fs), int((tmax - GUARD) * fs)


def phases(fieldact):
    phi = np.angle(hilbert(fieldact - fieldact.mean(axis=0), axis=0))
    return phi[g0:g1]


def neighbour_offsets(phi):
    d = np.exp(1j * (phi[:, :-1] - phi[:, 1:]))
    return np.angle(d.mean(axis=0))


results = {}
for name, cfg in CONFIGS.items():
    p_head = cfg['p_head']
    p_blocks = [np.linspace(p_head, p_head * (1 + d / 100.0), N)
                for d in DELTAS]
    p_all = np.concatenate(p_blocks)
    M_all = np.kron(np.eye(len(DELTAS)), K)

    print(f'{name} theta: integrating {len(DELTAS)} synaptic chains '
          f'({p_all.size} nodes)...')
    fa_c = integrate(cfg, p_all, M_all)
    phi = phases(fa_c)
    res = dict(p=np.array(p_blocks), dphi=np.zeros((len(DELTAS), N - 1)))
    for k in range(len(DELTAS)):
        res['dphi'][k] = neighbour_offsets(phi[:, k * N:(k + 1) * N])
    results[name] = res

# Save the panel data for reuse.
np.savez(RESULTS / 'synaptic_chain_phase_offsets_data.npz',
         **TIMING_METADATA, dt=dt, sample_dt=dt*downsamp,
         integrator='forward Euler; all derivatives from pre-step state',
         phase_guard_s=GUARD, phase_analysis_duration_s=tmax-2*GUARD, K=K,
         deltas=DELTAS, N=N, L=L, edr_lambda=EDR_LAMBDA, r=R_MS,
         **{f'{k}_{name}': results[name][k]
            for name in results for k in ('p', 'dphi')})


COLORS = {'slow': '#2a78d6', 'fast': '#eb6834'}
fig, ax = plt.subplots(figsize=(4.3, 3.5), constrained_layout=True)
for name, color in COLORS.items():
    p = results[name]['p']
    dphi = results[name]['dphi']
    detuning = (p[:, :-1] - p[:, 1:]) * 1000
    ax.scatter(detuning.ravel(), dphi.ravel(), s=10, color=color,
               alpha=.22, edgecolors='none')
    x, y = detuning.mean(axis=1), dphi.mean(axis=1)
    order = np.argsort(x)
    ax.plot(x[order], y[order], '-o', color=color, lw=1.8, ms=4,
            mec='white', mew=.7, label=name.capitalize() + ' theta')
ax.axhline(0, color='#aaaaaa', lw=.8)
ax.axvline(0, color='#aaaaaa', lw=.8)
ax.set_xlabel(r'$p_i-p_{i+1}$ ($10^{-3}$ s$^{-1}$)')
ax.set_ylabel(r'Neighbour phase offset $\Delta\phi_{i,i+1}$ (rad)')
ax.set_title('A', loc='left', fontweight='bold')
ax.legend(frameon=False, fontsize=8)
for ext in ('png', 'svg'):
    fig.savefig(RESULTS / f'synaptic_chain_phase_offsets.{ext}', dpi=300, bbox_inches='tight')
plt.close(fig)
