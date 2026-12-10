"""Compute phase response and phase interaction functions."""
# Generates Figure 4B, Figure 4E, and Supplementary Figure S3B.

from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(exist_ok=True)
SETTLING_S, RECORDING_S, PHASE_GUARD_S = 2.0, 40.0, 2.0
TIMING_METADATA = dict(t_trans=SETTLING_S, t_rec=RECORDING_S,
                       t_total=SETTLING_S + RECORDING_S)

import numpy as np
import matplotlib.pyplot as plt
from phase_response_model import (
    CONFIGS, DT, N_ORB, NP_GRID, adjoint_prc, direct_prc_check,
    interaction_function, normalise_prc, one_period_orbit,
    settle_and_period,
)


# Figure 4B: synaptic phase interaction.

results = {}
for name, cfg in CONFIGS.items():
    p_ms = cfg['p_ms']
    p = p_ms * (1 + np.linspace(-0.12, 0.12, NP_GRID))
    ic = NP_GRID // 2

    print(f'--- {name} theta ---')
    anchors, T0 = settle_and_period(cfg, p, SETTLING_S, RECORDING_S)
    orbit, T, closure = one_period_orbit(cfg, p, anchors, T0)
    print(f'  period T(p_ms) = {T[ic]*1000:.3f} ms  '
          f'(f = {1/T[ic]:.3f} Hz), worst orbit closure = {closure.max():.2e}')

    Zraw, omega = adjoint_prc(cfg, orbit, T)
    Z, quality = normalise_prc(cfg, p, orbit, Zraw, T)
    print(f'  adjoint quality (max |Z.F/omega - 1|) = {quality.max():.2e}')

    G = interaction_function(cfg, orbit, Z, T)
    dpsi = 2 * np.pi / N_ORB
    G0 = G[0]
    Godd_slope = (G[1] - G[-1]) / (2 * dpsi)
    print(f'  Gamma(0)/2pi at p_ms = {G0[ic]/2/np.pi:+.3f} Hz '
          f'(intrinsic f = {1/T[ic]:.3f} Hz)')
    print(f'  Gamma_odd\'(0) at p_ms = {Godd_slope[ic]:+.3f} (>0 = stable sync)')

    theta_k, meas, zpred = direct_prc_check(cfg, p_ms, orbit[:, :, ic],
                                            Z[:, :, ic], T[ic])
    err = np.max(np.abs(meas - zpred)) / np.max(np.abs(zpred))
    print(f'  direct-kick PRC check: max rel. deviation = {err:.1%}')

    results[name] = dict(Z=Z[:, :, ic], G=G,
                         theta_k=theta_k, prc_meas=meas, prc_pred=zpred)

# Save the PRC and interaction data for Figure 4E and Supplementary Figure S3B.
np.savez(RESULTS / 'prc_results.npz',
         **TIMING_METADATA, dt=DT,
         Z_slow=results['slow']['Z'], Z_fast=results['fast']['Z'],
         G_slow=results['slow']['G'][:, NP_GRID // 2],
         G_fast=results['fast']['G'][:, NP_GRID // 2],
         n_orb=N_ORB)


COLORS = {'slow': '#2a78d6', 'fast': '#eb6834'}
phase = np.arange(N_ORB) * (2 * np.pi / N_ORB)
fig, ax = plt.subplots(figsize=(4.3, 3.5), constrained_layout=True)
for name, color in COLORS.items():
    gamma = results[name]['G'][:, NP_GRID // 2]
    ax.plot(phase, gamma / (2 * np.pi), color=color, lw=1.8,
            label=name.capitalize() + ' theta')
ax.axhline(0, color='#aaaaaa', lw=.8)
ax.set_xlim(0, 2 * np.pi)
ax.set_xticks([0, np.pi, 2 * np.pi], ['0', r'\pi', r'$2\pi$'])
ax.set_xlabel(r'Phase difference $\psi$')
ax.set_ylabel(r'$\Gamma(\psi)/2\pi$ (Hz)')
ax.set_title('B', loc='left', fontweight='bold')
ax.legend(frameon=False, fontsize=8)
for ext in ('png', 'svg'):
    fig.savefig(RESULTS / f'synaptic_phase_interaction.{ext}', dpi=300, bbox_inches='tight')
plt.close(fig)


# Figure 4E: diffusive phase interaction, H(psi) = Gamma(psi) - Gamma(0).

import numpy as np
import matplotlib.pyplot as plt

COLORS = {'slow': '#2a78d6', 'fast': '#eb6834'}
with np.load(RESULTS / 'prc_results.npz') as data:
    n = int(data['n_orb'])
    phase = np.arange(n) * (2 * np.pi / n)
    fig, ax = plt.subplots(figsize=(4.3, 3.5), constrained_layout=True)
    interaction_data = {'phase': phase}
    for name, color in COLORS.items():
        gamma = data[f'G_{name}']
        interaction = gamma - gamma[0]
        interaction_data[f'H_{name}'] = interaction
        ax.plot(phase, interaction / (2 * np.pi), color=color,
                lw=1.8, label=name.capitalize() + ' theta')
np.savez(RESULTS / 'diffusive_phase_interaction_data.npz', **interaction_data)

ax.axhline(0, color='#aaaaaa', lw=.8)
ax.set_xlim(0, 2 * np.pi)
ax.set_xticks([0, np.pi, 2 * np.pi], ['0', r'$\pi$', r'$2\pi$'])
ax.set_xlabel(r'Phase difference $\psi$')
ax.set_ylabel(r'$H(\psi)/2\pi$ (Hz)')
ax.set_title('E', loc='left', fontweight='bold')
ax.legend(frameon=False, fontsize=8)
for ext in ('png', 'svg'):
    fig.savefig(RESULTS / f'diffusive_phase_interaction.{ext}', dpi=300, bbox_inches='tight')
plt.close(fig)


# Supplementary Figure S3B: phase response curves.
fig, ax = plt.subplots(figsize=(4.3, 3.5), constrained_layout=True)
phase = np.arange(N_ORB) * (2 * np.pi / N_ORB)
for name, color in COLORS.items():
    ax.plot(phase, results[name]['Z'][:, 7], color=color, lw=1.8,
            label=name.capitalize() + ' theta')
ax.axhline(0, color='#aaaaaa', lw=.8)
ax.set_xlim(0, 2 * np.pi)
ax.set_xticks([0, np.pi, 2 * np.pi], ['0', r'$\pi$', r'$2\pi$'])
ax.set_xlabel(r'Oscillator phase $\theta$')
ax.set_ylabel(r'$Z_{y_3}(\theta)$ (rad per unit $y_3$)')
ax.set_title('B', loc='left', fontweight='bold')
ax.legend(frameon=False, fontsize=8)
for ext in ('png', 'svg'):
    fig.savefig(RESULTS / f'phase_response_curve.{ext}', dpi=300, bbox_inches='tight')
plt.close(fig)
