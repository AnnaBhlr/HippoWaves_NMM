"""Run the pyramidal gain sweep and plot Supplementary Figure S3A."""
# Varies external input p and pyramidal gain r0; interneuron gain stays fixed.
# The two frequency maps are the panels used in Supplementary Figure S3A.

from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(exist_ok=True)
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MultipleLocator
import numpy as np

C = 135.0
C1, C2, C3, C4 = C, .8*C, .25*C, .25*C
R_INTERNEURON = .56
R0_REFERENCE = .56
CONFIGS = {
    'slow': dict(A=7., B=15., a=100., b=50., ad=50., alpha=.40, beta=.25, p_ms=2.4),
    'fast': dict(A=5.6, B=21., a=80., b=70., ad=90., alpha=.55, beta=.35, p_ms=2.0),
}
P_GRID = np.round(np.arange(0., 5.+1e-9, .02), 10)
R0_GRID = np.round(np.arange(.20, 1.+1e-9, .01), 10)
DT, SETTLE_S, RECORD_S, DOWNSAMP = .001, 2., 20., 10
AMP_TOL = .01


def expit(x):
    return np.exp(-np.logaddexp(0, -x))


def derivatives(state, p, r0, cfg):
    x0, x1, x2, x3, y0, y1, y2, y3 = state
    A, B, a, b, ad = (cfg[k] for k in ('A', 'B', 'a', 'b', 'ad'))
    sp = 5 * expit(r0 * (C2*x1 - C4*x2 + C*cfg['alpha']*x3 - 6))
    se = 5 * expit(R_INTERNEURON * (C1*x0 - C*cfg['beta']*x2 - 6))
    si = 5 * expit(R_INTERNEURON * (C3*x0 - 6))
    return np.array([
        y0, y1, y2, y3,
        A*a*sp - 2*a*y0 - a*a*x0,
        A*a*(p+se) - 2*a*y1 - a*a*x1,
        B*b*si - 2*b*y2 - b*b*x2,
        -2*ad*y3 - ad*ad*x3,
    ])


def estimate_frequency(activity, sample_dt):
    amplitude = .5*np.ptp(activity, axis=0)
    n = activity.shape[1]
    spectrum = np.abs(np.fft.rfft(
        (activity-activity.mean(axis=0))*np.hanning(len(activity))[:, None], axis=0))
    spectrum[0] = 0
    k = np.clip(spectrum.argmax(axis=0), 1, len(spectrum)-2)
    left, centre, right = (spectrum[k+offset, np.arange(n)] for offset in (-1, 0, 1))
    denom = left-2*centre+right
    shift = np.divide(.5*(left-right), denom,
                      out=np.zeros(n), where=np.abs(denom)>0)
    frequency = (k+shift)/(len(activity)*sample_dt)
    frequency[amplitude < AMP_TOL] = np.nan
    return frequency, amplitude


def run_sweep(cfg):
    p, r0 = (x.ravel() for x in np.meshgrid(P_GRID, R0_GRID))
    initial = np.random.default_rng(0).uniform(-1, 1, size=(8, 1))
    state = np.repeat(initial, len(p), axis=1)
    n_settle, n_run = round(SETTLE_S/DT), round(RECORD_S/DT)
    activity = np.empty((n_run//DOWNSAMP, len(p)))
    k = 0
    for i in range(n_settle+n_run):
        state += DT*derivatives(state, p, r0, cfg)
        j = i-n_settle
        if j >= 0 and j % DOWNSAMP == 0:
            activity[k] = C2*state[1]-C4*state[2]+C*cfg['alpha']*state[3]
            k += 1
    assert k == len(activity) and np.isfinite(activity).all()
    frequency, amplitude = estimate_frequency(activity, DT*DOWNSAMP)
    shape = (len(R0_GRID), len(P_GRID))
    return frequency.reshape(shape), amplitude.reshape(shape)


arrays = dict(p_grid=P_GRID, r0_grid=R0_GRID, r0_reference=R0_REFERENCE,
              r_interneuron=R_INTERNEURON, gain_population='pyramidal',
              dt=DT, teq=SETTLE_S, tmax=RECORD_S, downsamp=DOWNSAMP,
              amplitude_threshold=AMP_TOL,
              integrator='forward Euler, simultaneous derivatives')
for name, cfg in CONFIGS.items():
    print(f'Running {name} theta gain sweep')
    frequency, amplitude = run_sweep(cfg)
    arrays[f'freq_{name}'] = frequency
    arrays[f'amp_{name}'] = amplitude
np.savez_compressed(RESULTS / 'pyramidal_gain_sweep_results.npz', **arrays)

FIGURE_WIDTH_MM, FIGURE_HEIGHT_MM = 130.0, 274.79952 / 72 * 25.4
EXPORT_DPI = 300
SERIES = {
    'slow': {'label': 'Slow theta', 'colour': '#2a78d6', 'p0': 2.4, 'cmap': 'Blues'},
    'fast': {'label': 'Fast theta', 'colour': '#eb6834', 'p0': 2.0, 'cmap': 'Oranges'},
}
shown = (P_GRID >= 1) & (P_GRID <= 4)
fig, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH_MM/25.4, FIGURE_HEIGHT_MM/25.4),
                         layout='constrained')
fig.get_layout_engine().set(w_pad=.035, h_pad=.045, wspace=.055)
halo = [pe.withStroke(linewidth=2.5, foreground='white')]
for ax, (name, style) in zip(axes, SERIES.items()):
    frequencies = arrays[f'freq_{name}']
    cmap = ListedColormap(plt.get_cmap(style['cmap'])(np.linspace(.15, 1, 256)))
    cmap.set_bad('#f0efec')
    vmin, vmax = np.nanpercentile(frequencies[:, shown], [5, 99.5])
    im = ax.pcolormesh(P_GRID, R0_GRID, frequencies, cmap=cmap,
                       vmin=vmin, vmax=vmax, shading='nearest', rasterized=True)
    cb = fig.colorbar(im, ax=ax, pad=.025, fraction=.055, aspect=35)
    cb.set_label('Intrinsic frequency (Hz)', labelpad=3)
    cb.outline.set_edgecolor('black')
    cb.ax.tick_params(labelsize=7.5, length=2.5, pad=2)
    ax.axvline(style['p0'], color='#0b0b0b', lw=1, ls=(0, (5, 3)),
               path_effects=halo, zorder=4)
    ax.axhline(R0_REFERENCE, color='#0b0b0b', lw=1, ls=(0, (5, 3)),
               path_effects=halo, zorder=4)
    ax.plot(style['p0'], R0_REFERENCE, marker='o', ms=6, mfc='white',
            mec='#0b0b0b', mew=1.2, zorder=5)
    ax.set(xlim=(1, 4), ylim=(R0_GRID[0]-.005, R0_GRID[-1]+.005),
           xlabel=r'External input $p$ (s$^{-1}$)',
           ylabel=r'Pyramidal gain $r_0$ (mV$^{-1}$)')
    ax.set_xticks([1, 2, 3, 4])
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.set_title(style['label'], fontsize=9, color=style['colour'], pad=7)
    ax.tick_params(direction='in', labelsize=8, length=3, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor('black')
axes[0].text(-.18, 1.08, 'A', transform=axes[0].transAxes,
            fontweight='bold', fontsize=11)
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 8.5,
                     'svg.fonttype': 'none', 'figure.facecolor': 'white',
                     'axes.facecolor': 'white', 'savefig.facecolor': 'white'})
for ext in ('png', 'svg'):
    output = RESULTS / f'intrinsic_frequency_sweeps.{ext}'
    fig.savefig(output, dpi=EXPORT_DPI)
    print(f'Written {output}')
plt.close(fig)
