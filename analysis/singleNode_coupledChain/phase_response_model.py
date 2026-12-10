"""Shared Jansen-Rit oscillator model and phase-response calculations."""
# Shared utilities for the scripts in this subfolder. The frequency sweeps use the oscillator functions; the phase-interaction script also uses the orbit, adjoint, PRC, and interaction calculations.

from numba import njit
from numba.extending import register_jitable
import numpy as np

C = 135
C1, C2, C3, C4 = C * 1.0, C * 0.8, C * 0.25, C * 0.25
e0, v0 = 2.5, 6.0
R_MS = 0.56

CONFIGS = {
    'slow': dict(A=7.0, B=15.0, a=100.0, b=50.0, ad=50.0,
                 alpha=0.40, beta=0.25, p_ms=2.4),
    'fast': dict(A=5.6, B=21.0, a=80.0, b=70.0, ad=90.0,
                 alpha=0.55, beta=0.35, p_ms=2.0),
}

NP_GRID = 9
N_ORB = 4096
DT = 1e-4


@register_jitable
def S(v, r=R_MS):
    return 2.0 * e0 / (1.0 + np.exp(r * (v0 - v)))


def Sprime(v, r=R_MS):
    s = S(v, r)
    return r * s * (1.0 - s / (2.0 * e0))


def make_F(cfg, p, self_coupled=False, *, coupling=None):
    if coupling is None:
        coupling = 'synaptic' if self_coupled else 'uncoupled'
    if coupling not in ('uncoupled', 'synaptic', 'diffusive'):
        raise ValueError(f'Unknown coupling mode: {coupling}')
    A, B = cfg['A'], cfg['B']
    a, b, ad = cfg['a'], cfg['b'], cfg['ad']
    al, be = cfg['alpha'], cfg['beta']

    def F(X):
        x0, x1, x2, x3, y0, y1, y2, y3 = X
        vp = C2 * x1 - C4 * x2 + C * al * x3
        sp = S(vp)
        out = np.empty_like(X)
        out[0] = y0
        out[1] = y1
        out[2] = y2
        out[3] = y3
        out[4] = A * a * sp - 2 * a * y0 - a**2 * x0
        out[5] = A * a * (p + S(C1 * x0 - C * be * x2)) - 2 * a * y1 - a**2 * x1
        out[6] = B * b * S(C3 * x0) - 2 * b * y2 - b**2 * x2
        out[7] = -2 * ad * y3 - ad**2 * x3
        if coupling == 'synaptic':
            out[7] = out[7] + A * ad * sp
        elif coupling == 'diffusive':
            out[7] = out[7] + A * ad * (sp - sp)
        return out
    return F


@register_jitable
def rk4(F, X, h):
    k1 = F(X)
    k2 = F(X + 0.5 * h * k1)
    k3 = F(X + 0.5 * h * k2)
    k4 = F(X + h * k3)
    return X + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def vp_of(X, cfg):
    return C2 * X[1] - C4 * X[2] + C * cfg['alpha'] * X[3]


@njit
def record_rk4(F, X, h, nsettle, nrec):
    for _ in range(nsettle):
        X = rk4(F, X, h)
    states = np.empty((nrec, X.shape[0], X.shape[1]))
    for i in range(nrec):
        X = rk4(F, X, h)
        states[i] = X
    return states


def settle_and_period(cfg, p, t_trans, t_rec, self_coupled=False, *, coupling=None):
    """Estimate periods from the last ten upward-crossing intervals."""
    ncols = p.size
    F = make_F(cfg, p, self_coupled, coupling=coupling)
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(8, 1)) * np.ones((8, ncols))
    states = record_rk4(njit(F), X, DT, int(t_trans / DT), int(t_rec / DT))
    vp = C2 * states[:, 1] - C4 * states[:, 2] + C * cfg['alpha'] * states[:, 3]
    vm = vp.mean(axis=0)
    T = np.empty(ncols)
    anchors = np.empty((8, ncols))
    for c in range(ncols):
        s = vp[:, c] - vm[c]
        up = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
        tc = (up + s[up] / (s[up] - s[up + 1])) * DT
        if len(tc) < 11:
            raise ValueError("Too few crossings to estimate ten periods")
        T[c] = np.mean(np.diff(tc)[-10:])
        anchors[:, c] = states[up[-1], :, c]
    return anchors, T


def one_period_orbit(cfg, p, anchors, T):
    """Refine the period using orbit closure and sample the orbit."""
    F = make_F(cfg, p)
    for _ in range(2):
        h = T / N_ORB
        X = anchors.copy()
        orbit = np.empty((N_ORB, 8, p.size))
        for n in range(N_ORB):
            orbit[n] = X
            X = rk4(F, X, h)
        dX = X - anchors
        Fa = F(anchors)
        dT = np.sum(dX * Fa, axis=0) / np.sum(Fa * Fa, axis=0)
        T = T - dT
    closure = np.linalg.norm(X - anchors, axis=0) / np.linalg.norm(anchors, axis=0)
    return orbit, T, closure


def jacobians(cfg, orbit):
    """Evaluate the Jacobian along the orbit."""
    A, B = cfg['A'], cfg['B']
    a, b, ad = cfg['a'], cfg['b'], cfg['ad']
    al, be = cfg['alpha'], cfg['beta']
    N, _, ncols = orbit.shape
    x0, x1, x2, x3 = orbit[:, 0], orbit[:, 1], orbit[:, 2], orbit[:, 3]
    vp = C2 * x1 - C4 * x2 + C * al * x3
    dvp = Sprime(vp)
    du1 = Sprime(C1 * x0 - C * be * x2)
    du2 = Sprime(C3 * x0)
    J = np.zeros((N, ncols, 8, 8))
    J[:, :, 0, 4] = 1.0
    J[:, :, 1, 5] = 1.0
    J[:, :, 2, 6] = 1.0
    J[:, :, 3, 7] = 1.0
    J[:, :, 4, 0] = -a**2
    J[:, :, 4, 1] = A * a * dvp * C2
    J[:, :, 4, 2] = -A * a * dvp * C4
    J[:, :, 4, 3] = A * a * dvp * C * al
    J[:, :, 4, 4] = -2 * a
    J[:, :, 5, 0] = A * a * du1 * C1
    J[:, :, 5, 1] = -a**2
    J[:, :, 5, 2] = -A * a * du1 * C * be
    J[:, :, 5, 5] = -2 * a
    J[:, :, 6, 0] = B * b * du2 * C3
    J[:, :, 6, 2] = -b**2
    J[:, :, 6, 6] = -2 * b
    J[:, :, 7, 3] = -ad**2
    J[:, :, 7, 7] = -2 * ad
    return J


def adjoint_prc(cfg, orbit, T, max_periods=40, tol=1e-10):
    """Integrate the adjoint backwards until it is periodic."""
    N, _, ncols = orbit.shape
    J = jacobians(cfg, orbit)
    JT = np.swapaxes(J, 2, 3)
    h = (T / N)
    omega = 2 * np.pi / T

    F = make_F(cfg, np.zeros(ncols))

    def G(JTn, Z):
        return -np.einsum('cij,cj->ci', JTn, Z)

    Z = np.ones((ncols, 8))
    Zstore = np.empty((N, 8, ncols))
    prev = None
    for period in range(max_periods):
        for n in range(N - 1, -1, -1):
            JTn = JT[n]
            JTm = JT[n - 1] if n > 0 else JT[N - 1]
            JTh = 0.5 * (JTn + JTm)
            hb = -h[:, None]
            k1 = G(JTn, Z)
            k2 = G(JTh, Z + 0.5 * hb * k1)
            k3 = G(JTh, Z + 0.5 * hb * k2)
            k4 = G(JTm, Z + hb * k3)
            Z = Z + (hb / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            Zstore[n] = Z.T
        Z = Z / np.maximum(np.abs(Z).max(axis=1, keepdims=True), 1e-300)
        if prev is not None:
            diff = np.max(np.abs(Z - prev) / np.maximum(np.abs(prev), 1e-12))
            if diff < tol:
                break
        prev = Z.copy()

    return Zstore, omega


def normalise_prc(cfg, p, orbit, Zstore, T):
    """Scale the adjoint so its dot product with the velocity equals the angular frequency."""
    F = make_F(cfg, p)
    N = orbit.shape[0]
    omega = 2 * np.pi / T
    ZF = np.einsum('nsc,nsc->nc', Zstore, np.stack([F(orbit[n]) for n in range(N)]))
    scale = omega / ZF.mean(axis=0)
    Z = Zstore * scale[None, None, :]
    ZFn = ZF * scale[None, :] / omega[None, :]
    quality = np.max(np.abs(ZFn - 1.0), axis=0)
    return Z, quality


def interaction_function(cfg, orbit, Z, T):
    """Circularly correlate the phase response with the presynaptic drive."""
    A, ad = cfg['A'], cfg['ad']
    vp = C2 * orbit[:, 1] - C4 * orbit[:, 2] + C * cfg['alpha'] * orbit[:, 3]
    W = A * ad * S(vp)
    Zy3 = Z[:, 7, :]
    N = W.shape[0]
    G = np.fft.ifft(np.conj(np.fft.fft(Zy3, axis=0)) * np.fft.fft(W, axis=0),
                    axis=0).real / N
    return G


def direct_prc_check(cfg, p_scalar, orbit_c, Z_c, T_c, eps=0.5, n_phases=8):
    """Compare phase shifts after small kicks with the adjoint prediction."""
    idx = (np.arange(n_phases) * N_ORB) // n_phases
    base = orbit_c[idx].T
    pert = base.copy()
    pert[7] += eps
    X = np.concatenate([base, pert], axis=1)
    p = np.full(X.shape[1], p_scalar)
    F = make_F(cfg, p)
    tsim, rec_t = 6.0, 1.5
    nstep = int(tsim / DT)
    nrec = int(rec_t / DT)
    vps = np.empty((nrec, X.shape[1]))
    for i in range(nstep):
        X = rk4(F, X, DT)
        if i >= nstep - nrec:
            vps[i - (nstep - nrec)] = vp_of(X, cfg)
    shifts = np.empty(n_phases)
    for k in range(n_phases):
        tb = _last_crossings(vps[:, k])
        tp = _last_crossings(vps[:, n_phases + k])
        m = min(len(tb), len(tp), 5)
        d = np.mean(tb[-m:] - tp[-m:])
        d = (d + T_c / 2) % T_c - T_c / 2
        shifts[k] = 2 * np.pi * d / T_c
    theta = 2 * np.pi * idx / N_ORB
    return theta, shifts / eps, Z_c[idx, 7]


def _last_crossings(v):
    s = v - v.mean()
    up = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    return (up + s[up] / (s[up] - s[up + 1])) * DT
