"""Full hippocampal surface with filtered diffusive firing-rate coupling.

Adapted from simulation/hippocampus_only/JansenRitModel_8equations.py,
which derives from Carlos Coronel's Jansen--Rit implementation. All eight
local equations and the explicit Euler update are retained. The long-range
input changes from K @ S(v) to K @ S(v) - S(v), with row-normalised K.
"""
# Simulation model used to generate data for Supplementary Figure S4A-C.

from pathlib import Path
import time

import numpy as np
from numba import njit

TAIL_VERTEX = 376
CONFIGS = {
    'slow': dict(A=7.0, B=15.0, a=100.0, b=50.0, ad=50.0,
                 alpha=0.40, beta=0.25, p_head=2.4),
    'fast': dict(A=5.6, B=21.0, a=80.0, b=70.0, ad=90.0,
                 alpha=0.55, beta=0.35, p_head=2.0),
}


def prepare_geometry(root, cache_dir, edr_lambda=0.3):
    """Exact surface geodesics; dense, zero-diagonal, row-normalised EDR."""
    import pyvista as pv
    import pygeodesic.geodesic as geodesic

    root = Path(root)
    mesh_path = root / 'data/meshes/hippocampus.vtk'
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f'geometry_edr_{edr_lambda:g}.npz'
    if cache.exists():
        with np.load(cache) as saved:
            print(f'Loading exact geodesic connectivity: {cache.name}', flush=True)
            return {key: saved[key] for key in saved.files}

    mesh = pv.read(mesh_path)
    vertices = np.asarray(mesh.points, dtype=np.float64)
    faces = np.asarray(mesh.faces.reshape(-1, 4)[:, 1:], dtype=np.int32)
    solver = geodesic.PyGeodesicAlgorithmExact(vertices, faces)
    d_tail, _ = solver.geodesicDistances(np.array([TAIL_VERTEX], dtype=np.int32))
    s = d_tail.max() - d_tail

    n = len(vertices)
    weights = np.empty((n, n), dtype=np.float64)
    start = time.perf_counter()
    for i in range(n):
        distance, _ = solver.geodesicDistances(np.array([i], dtype=np.int32))
        weights[i] = np.exp(-edr_lambda * distance)
        weights[i, i] = 0.0
        if (i + 1) % 250 == 0 or i == n - 1:
            print(f'Exact geodesics: {i + 1}/{n} vertices '
                  f'({time.perf_counter() - start:.1f} s)', flush=True)
    # The exact distance is symmetric; remove floating-point asymmetry.
    weights = 0.5 * (weights + weights.T)
    weights /= weights.sum(axis=1, keepdims=True)
    result = dict(vertices=vertices, faces=faces, K=weights,
                  s_head2tail_mm=s, distance_from_tail_mm=d_tail,
                  tail_vertex=TAIL_VERTEX, edr_lambda=edr_lambda)
    np.savez(cache, **result)
    print(f'Saved {cache.name}; {n} nodes, length {s.max():.3f} mm', flush=True)
    return result


def parameter_vector(config):
    return np.array([config[key] for key in
                     ('A', 'B', 'a', 'b', 'ad', 'alpha', 'beta')])


@njit(cache=True)
def sigmoid(v):
    return 5.0 / (1.0 + np.exp(0.56 * (6.0 - v)))


@njit(cache=True)
def seed_noise(seed):
    np.random.seed(seed)


@njit(cache=True)
def euler_step(state, coupling, p, parameters, dt, sigma):
    """All derivatives use the old state, matching the original surface code."""
    A, B, a, b, ad, alpha, beta = parameters
    n = p.size
    rates = np.empty(n)
    for i in range(n):
        rates[i] = sigmoid(108.0 * state[1, i] - 33.75 * state[2, i]
                           + 135.0 * alpha * state[3, i])
    drive = coupling @ rates - rates
    for i in range(n):
        x0, x1, x2, x3 = state[0, i], state[1, i], state[2, i], state[3, i]
        y0, y1, y2, y3 = state[4, i], state[5, i], state[6, i], state[7, i]
        noise = sigma * np.random.normal() if sigma > 0 else 0.0
        state[0, i] = x0 + dt * y0
        state[1, i] = x1 + dt * y1
        state[2, i] = x2 + dt * y2
        state[3, i] = x3 + dt * y3
        state[4, i] = y0 + dt * (A * a * rates[i] - 2 * a * y0 - a * a * x0)
        state[5, i] = y1 + dt * (A * a * (p[i] + noise +
                                   sigmoid(135.0 * x0 - 135.0 * beta * x2))
                                   - 2 * a * y1 - a * a * x1)
        state[6, i] = y2 + dt * (B * b * sigmoid(33.75 * x0)
                                   - 2 * b * y2 - b * b * x2)
        state[7, i] = y3 + dt * (A * ad * drive[i]
                                   - 2 * ad * y3 - ad * ad * x3)


@njit(cache=True)
def integrate_chunk(state, coupling, p, parameters, dt, sigma, steps, stride):
    field = np.empty((steps // stride, p.size))
    cursor = 0
    for step in range(steps):
        euler_step(state, coupling, p, parameters, dt, sigma)
        if (step + 1) % stride == 0:
            field[cursor] = (108.0 * state[1] - 33.75 * state[2]
                             + 135.0 * parameters[5] * state[3])
            cursor += 1
    return field


def simulate(geometry, regime, gradient_percent=10.0, duration=40.0,
             burn_in=2.0, dt=0.001, sample_dt=0.01, sigma=0.1, seed=0):
    config = CONFIGS[regime]
    params = parameter_vector(config)
    s = geometry['s_head2tail_mm']
    p = config['p_head'] * (1 + (gradient_percent / 100) * s / s.max())
    stride = int(round(sample_dt / dt))
    steps = int(round(duration / dt))
    warmup = int(round(burn_in / dt))
    initial = np.random.default_rng(seed).uniform(-1, 1, (8, p.size))
    state = initial.copy()
    K = np.ascontiguousarray(geometry['K'])
    seed_noise(seed + 1)
    start = time.perf_counter()
    print(f'{regime}: {p.size} nodes, p={p.min():.4f}..{p.max():.4f}, '
          f'{burn_in:g} s equilibration + {duration:g} s recording', flush=True)
    if warmup:
        integrate_chunk(state, K, p, params, dt, sigma, warmup, stride)
    output = np.empty((steps // stride + 1, p.size))
    output[0] = 108 * state[1] - 33.75 * state[2] + 135 * config['alpha'] * state[3]
    chunk_steps = max(stride, int(round(2.0 / sample_dt)) * stride)
    completed, cursor = 0, 1
    while completed < steps:
        count = min(chunk_steps, steps - completed)
        field = integrate_chunk(state, K, p, params, dt, sigma, count, stride)
        output[cursor:cursor + len(field)] = field
        cursor += len(field)
        completed += count
        print(f'{regime}: simulated {completed * dt:.1f}/{duration:g} s '
              f'(wall time {time.perf_counter() - start:.1f} s)', flush=True)
    metadata = dict(regime=regime, gradient_percent=gradient_percent,
                    duration_s=duration, burn_in_s=burn_in, dt_s=dt,
                    sample_dt_s=sample_dt, sigma_input=sigma,
                    seed_initial=seed, seed_noise=seed + 1,
                    noise='independent Gaussian input per Euler step; no sqrt(dt) rescaling',
                    integration='explicit forward Euler, simultaneous update',
                    coupling='K @ S(v) - S(v); row-normalised exact-geodesic EDR',
                    edr_lambda_per_mm=float(geometry['edr_lambda']),
                    nodes=p.size, length_mm=float(s.max()),
                    parameters=config, wall_seconds=time.perf_counter() - start)
    return dict(time_s=np.arange(len(output)) * sample_dt, fieldact=output,
                p=p, s_head2tail_mm=s, vertices=geometry['vertices'],
                faces=geometry['faces'], initial_state=initial,
                final_state=state, metadata=metadata)
