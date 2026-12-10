# Run the diffusive hippocampus simulation for Supplementary Figure S4A-C.
import json
from pathlib import Path

import numpy as np
from scipy.io import savemat
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = Path('/path/to/HippoCortexWaves')  # Change this to the project root

from model import prepare_geometry, simulate

THETA = 'both'
GRADIENT_PERCENT = 10.0
DURATION_S = 40.0
BURN_IN_S = 2.0
DT_S = 0.001
SAMPLE_DT_S = 0.01
NOISE_SD = 0.1
SEED = 0
EDR_LAMBDA = 0.3
THREADS = 2
OUTPUT_DIR = HERE / 'results'


def export_matlab(folder):
    metadata_text = (folder / 'simulation_metadata.json').read_text()
    metadata = json.loads(metadata_text)
    with np.load(folder / 'simulation.npz') as source:
        data = {name: source[name] for name in
                ('time_s', 'fieldact', 'vertices', 's_head2tail_mm', 'p')}
        data['faces'] = source['faces'].astype(np.float64) + 1
    data.update(regime=metadata['regime'],
                gradient_percent=metadata['gradient_percent'],
                metadata_json=metadata_text,
                coordinate_units='mm', time_units='s', activity_units='mV',
                source_npz=str((folder / 'simulation.npz').resolve()))
    destination = folder / 'simulation.mat'
    savemat(destination, data, do_compression=True, oned_as='column')
    print(f'Exported {destination}', flush=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
geometry = prepare_geometry(ROOT, HERE / 'cache', EDR_LAMBDA)
regimes = ('slow', 'fast') if THETA == 'both' else (THETA,)
with threadpool_limits(limits=THREADS, user_api='blas'):
    for regime in regimes:
        result = simulate(geometry, regime, GRADIENT_PERCENT, DURATION_S,
                          BURN_IN_S, DT_S, SAMPLE_DT_S, NOISE_SD, SEED)
        tag = f'{regime}_dp{GRADIENT_PERCENT:+g}'.replace('+', 'plus').replace('-', 'minus')
        folder = OUTPUT_DIR / tag
        folder.mkdir(parents=True, exist_ok=True)
        metadata = result.pop('metadata')
        (folder / 'simulation_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        np.savez_compressed(folder / 'simulation.npz', **result)
        np.savetxt(folder / 'node_parameters.csv',
                   np.column_stack([np.arange(len(result['p'])), result['s_head2tail_mm'], result['p']]),
                   delimiter=',', header='vertex_index_0based,s_head2tail_mm,p_per_s', comments='')
        print(f'Saved {folder / "simulation.npz"}', flush=True)
        export_matlab(folder)
