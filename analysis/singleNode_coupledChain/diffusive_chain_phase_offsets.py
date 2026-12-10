"""Simulate diffusive chains and measure neighbour phase offsets."""
# Analyzes the diffusive chain and generates Figure 4D.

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
C1, C2, C3, C4 = C, .8*C, .25*C, .25*C
e0, v0, R = 2.5, 6.0, .56
CONFIGS = {
    'slow': dict(A=7., B=15., a=100., b=50., ad=50., alpha=.40, beta=.25, p_head=2.4),
    'fast': dict(A=5.6, B=21., a=80., b=70., ad=90., alpha=.55, beta=.35, p_head=2.0),
}
N, L, EDR_LAMBDA = 20, 40., .3
DELTAS = np.arange(-10, 11, 2)
DT, DOWNSAMP = .001, 10
T_TRANS, T_REC, GUARD = SETTLING_S, RECORDING_S, PHASE_GUARD_S
FS = 1 / (DT * DOWNSAMP)
G0, G1 = int(GUARD * FS), int((T_REC - GUARD) * FS)

positions = np.linspace(0, L, N)
K = np.exp(-EDR_LAMBDA * np.abs(positions[:, None] - positions[None, :]))
np.fill_diagonal(K, 0)
K /= K.sum(axis=1, keepdims=True)


def sigmoid(v):
    return 2 * e0 / (1 + np.exp(R * (v0 - v)))


def integrate_diffusive(cfg, p):
    A, B, a, b, ad = (cfg[k] for k in ('A', 'B', 'a', 'b', 'ad'))
    alpha, beta = cfg['alpha'], cfg['beta']
    n_conditions = p.shape[1]
    M = np.kron(np.eye(n_conditions), K)
    P = p.reshape(-1, order='F')
    rng = np.random.default_rng(0)
    state = rng.uniform(-1, 1, size=(8, 1)) * np.ones((8, P.size))
    x0, x1, x2, x3, y0, y1, y2, y3 = state
    n_settle, n_run = int(T_TRANS / DT), int(T_REC / DT)
    activity = np.empty((n_run // DOWNSAMP, P.size), dtype=np.float32)
    sample = 0
    for i in range(n_settle + n_run):
        vp = C2*x1 - C4*x2 + C*alpha*x3
        sp = sigmoid(vp)
        coupling = M @ sp - sp
        dy0 = A*a*sp - 2*a*y0 - a*a*x0
        dy1 = A*a*(P + sigmoid(C1*x0-C*beta*x2)) - 2*a*y1 - a*a*x1
        dy2 = B*b*sigmoid(C3*x0) - 2*b*y2 - b*b*x2
        dy3 = A*ad*coupling - 2*ad*y3 - ad*ad*x3
        x0 += DT*y0; x1 += DT*y1; x2 += DT*y2; x3 += DT*y3
        y0 += DT*dy0; y1 += DT*dy1; y2 += DT*dy2; y3 += DT*dy3
        j = i - n_settle
        if j >= 0 and j % DOWNSAMP == 0:
            activity[sample] = C2*x1-C4*x2+C*alpha*x3
            sample += 1
    return activity.reshape(-1, N, n_conditions, order='F')


results = {}
for name, cfg in CONFIGS.items():
    p = np.stack([np.linspace(cfg['p_head'], cfg['p_head']*(1+d/100), N)
                  for d in DELTAS], axis=1)
    activity = integrate_diffusive(cfg, p)
    dphi = np.empty((N-1, len(DELTAS)))
    for j in range(len(DELTAS)):
        signal = activity[:, :, j] - activity[:, :, j].mean(axis=0)
        phase = np.angle(hilbert(signal, axis=0))[G0:G1]
        dphi[:, j] = np.angle(np.exp(1j*(phase[:, :-1]-phase[:, 1:])).mean(axis=0))
    results[f'p_{name}'] = p
    results[f'dphi_{name}'] = dphi
    results[f'deltas_{name}'] = DELTAS

np.savez(RESULTS / 'diffusive_chain_phase_offsets_data.npz',
         **TIMING_METADATA, dt=DT, sample_dt=DT*DOWNSAMP,
         phase_guard_s=GUARD, K=K, **results)


COLORS = {'slow': '#2a78d6', 'fast': '#eb6834'}
fig, ax = plt.subplots(figsize=(4.3, 3.5), constrained_layout=True)
for name, color in COLORS.items():
    p = results[f'p_{name}'].T
    dphi = results[f'dphi_{name}'].T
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
ax.set_title('D', loc='left', fontweight='bold')
ax.legend(frameon=False, fontsize=8)
for ext in ('png', 'svg'):
    fig.savefig(RESULTS / f'diffusive_chain_phase_offsets.{ext}', dpi=300, bbox_inches='tight')
plt.close(fig)
