"""Run the frequency sweep and plot the diffusive coupling panel."""
# Generates Figure 4F: uncoupled and diffusively coupled frequency versus input.

from numba import njit
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from phase_response_model import CONFIGS, make_F, vp_of

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(exist_ok=True)
T_TRANS, T_REC = 2.0, 40.0
TIMING_METADATA = dict(t_trans=T_TRANS, t_rec=T_REC, t_total=T_TRANS+T_REC)
INPUT_PERCENT = np.linspace(-10, 10, 9)
DT = 1e-3


@njit
def record_euler(F, state, dt, nsettle, nrec):
    for _ in range(nsettle):
        state = state + dt * F(state)
    recorded = np.empty((nrec, state.shape[0], state.shape[1]))
    for i in range(nrec):
        state = state + dt * F(state)
        recorded[i] = state
    return recorded


def frequency(cfg, p, coupling):
    F = make_F(cfg, p, coupling=coupling)
    state = np.random.default_rng(0).uniform(-1, 1, size=(8, 1))*np.ones((8, len(p)))
    states = record_euler(njit(F), state, DT, round(T_TRANS/DT), round(T_REC/DT))
    voltage = vp_of(states.transpose(1, 0, 2), cfg)
    voltage -= voltage.mean(axis=0)
    result = np.empty(len(p))
    for j in range(len(p)):
        v = voltage[:, j]
        up = np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0))
        crossings = (up + v[up]/(v[up]-v[up+1]))*DT
        result[j] = 1/np.diff(crossings)[-10:].mean()
    return result


data = dict(input_percent=INPUT_PERCENT, dt=DT, **TIMING_METADATA)
for name, cfg in CONFIGS.items():
    p = cfg['p_ms'] * (1 + INPUT_PERCENT/100)
    data[f'p_{name}'] = p
    data[f'f_int_{name}'] = frequency(cfg, p, 'uncoupled')
    data[f'Omega_diffusive_{name}'] = frequency(cfg, p, 'diffusive')
np.savez_compressed(RESULTS / 'diffusive_frequency_sweep_data.npz', **data)

COLORS = {'slow': '#2a78d6', 'fast': '#eb6834'}
fig, ax = plt.subplots(figsize=(4.3, 3.5), constrained_layout=True)
for name, color in COLORS.items():
    p = data[f'p_{name}']
    ax.plot(p, data[f'f_int_{name}'], 'o', ms=5, mfc='white',
            mec=color, mew=1.2, ls='none')
    ax.plot(p, data[f'Omega_diffusive_{name}'], 'x', ms=4,
            color=color, mew=1.0, ls='none')
ax.text(.04, .94, 'Fast theta', transform=ax.transAxes, color=COLORS['fast'],
        fontsize=8, va='top')
ax.text(.04, .38, 'Slow theta', transform=ax.transAxes, color=COLORS['slow'],
        fontsize=8, va='center')
ax.set_xlabel(r'External input $p$ (s$^{-1}$)')
ax.set_ylabel('Oscillation frequency (Hz)')
ax.set_title('F', loc='left', fontweight='bold')
ax.legend(handles=[
    Line2D([], [], marker='o', ls='none', ms=5, mfc='white', mec='#111111',
           mew=1.1, label='Uncoupled node'),
    Line2D([], [], marker='x', ls='none', ms=4, color='#111111',
           label='Coupled node')], frameon=False, fontsize=8)
for ext in ('png', 'svg'):
    fig.savefig(RESULTS / f'diffusive_frequency_sweep.{ext}', dpi=300, bbox_inches='tight')
plt.close(fig)
