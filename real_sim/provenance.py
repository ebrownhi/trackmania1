"""Immutable run identities, verified artifact caches, and new-run observation archives.

Historical results are never upgraded to authenticated runs. A cache is usable only
when config, implementation, runtime, inputs, result and every job artifact agree.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import tarfile
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (np.bool_, np.integer, np.floating)):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def canonical(value):
    return json.dumps(plain(value), sort_keys=True, separators=(',', ':'), allow_nan=False)


def sha256(path):
    with Path(path).open('rb') as f:
        h = hashlib.file_digest(f, 'sha256')
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(plain(data), f, indent=2, sort_keys=True, allow_nan=False)
            f.write('\n')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def implementation():
    files = sorted((ROOT / 'real_sim').glob('*.py')) + sorted((ROOT / 'code/sims').glob('*.py'))
    files += [ROOT/'code/pixi.toml', ROOT/'code/pixi.lock', ROOT/'code/setup_sims.sh']
    return {str(p.relative_to(ROOT)): sha256(p) for p in files if p.exists()}


def runtime():
    versions = {}
    for name in ['numpy', 'torch', 'scipy', 'scikit-learn', 'stable-baselines3', 'gymnasium',
                 'pybullet', 'l2f', 'gym-pybullet-drones']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = 'distribution metadata unavailable'
    # Pin the external source trees too: an editable install's version is insufficient.
    externals = {}
    for name in ['l2f', 'gym-pybullet-drones']:
        cwd = ROOT/'code/external'/name
        if cwd.exists():
            commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=cwd, text=True).strip()
            diff = subprocess.check_output(['git', 'diff', 'HEAD'], cwd=cwd)
            externals[name] = {'commit': commit, 'tracked_diff_sha256': hashlib.sha256(diff).hexdigest()}
    return {'python': platform.python_version(), 'machine': platform.machine(),
            'platform': platform.platform(), 'packages': versions, 'external_sources': externals}


class IntegrityError(RuntimeError):
    pass


class RunStore:
    def __init__(self, root, config, inputs=None, identity=None):
        self.identity = identity or {'schema': SCHEMA, 'config': plain(config), 'code': implementation(),
                                     'runtime': runtime(), 'inputs': inputs or {}}
        self._assert_sources()
        self.run_id = hashlib.sha256(canonical(self.identity).encode()).hexdigest()
        self.path = Path(root)/self.run_id[:16]
        self.path.mkdir(parents=True, exist_ok=True)
        manifest = self.path/'manifest.json'
        if manifest.exists():
            if json.loads(manifest.read_text())['identity'] != plain(self.identity):
                raise IntegrityError(f'Run identity mismatch: {manifest}')
        else:
            # Preserve the exact uncommitted implementation used, not just hashes
            # that might become impossible to resolve after later edits.
            if 'code' in self.identity:
                with tarfile.open(self.path/'source_snapshot.tar.gz', 'w:gz') as archive:
                    for name, digest in self.identity['code'].items():
                        if sha256(ROOT/name) != digest:
                            raise IntegrityError(f'Code changed before snapshot: {name}')
                        archive.add(ROOT/name, arcname=name)
            atomic_json(manifest, {'run_id': self.run_id, 'identity': self.identity,
                                  'created_utc': datetime.now(timezone.utc).isoformat(),
                                  'git_head_at_start': subprocess.check_output(
                                      ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()})

    def _assert_sources(self):
        if 'code' in self.identity:
            if implementation() != self.identity['code']:
                raise IntegrityError('Implementation changed during this run; start a new run identity')
            for name, digest in self.identity.get('inputs', {}).items():
                if sha256(ROOT/name) != digest:
                    raise IntegrityError(f'Input checkpoint changed: {name}')

    def job(self, key):
        if not key or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in key):
            raise ValueError(f'Unsafe job key: {key}')
        path = self.path/key
        path.mkdir(exist_ok=True)
        return path

    def load(self, key):
        path = self.job(key)
        seal = path/'seal.json'
        if not seal.exists():
            return None
        data = json.loads(seal.read_text())
        if data['run_id'] != self.run_id:
            raise IntegrityError(f'Wrong cache identity: {seal}')
        actual = {str(p.relative_to(path)) for p in path.rglob('*') if p.is_file() and p != seal}
        if actual != set(data['files']):
            raise IntegrityError(f'Artifact set changed: {path}')
        for name, digest in data['files'].items():
            if sha256(path/name) != digest:
                raise IntegrityError(f'Artifact changed: {path/name}')
        return json.loads((path/'result.json').read_text())

    def finish(self, key, result):
        self._assert_sources()
        path = self.job(key)
        if (path/'seal.json').exists():
            raise IntegrityError(f'Refusing to replace sealed job: {path}')
        atomic_json(path/'result.json', result)
        files = {str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob('*'))
                 if p.is_file() and p.name != 'seal.json'}
        atomic_json(path/'seal.json', {'run_id': self.run_id, 'files': files})
        return plain(result)


class EpisodeLog:
    def __init__(self, path, context=None):
        self.path, self.context = Path(path), context or {}

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open('w')
        return self

    def __call__(self, record):
        self.file.write(canonical(self.context | record) + '\n')
        self.file.flush()

    def __exit__(self, *exc):
        self.file.close()


def state_arrays(states):
    return {'p': np.array([s.p for s in states]), 'R': np.array([s.R for s in states]),
            'v': np.array([s.v for s in states]), 'w': np.array([s.w for s in states])}


def archive_flight(path, states, commands, applied, observations=None, **extra):
    arrays = state_arrays(states)
    arrays.update(commands=np.asarray(commands), applied=np.asarray(applied), **extra)
    if observations is not None:
        arrays['observations'] = np.asarray(observations)
    np.savez_compressed(path, **arrays)


def save_gp(path, gp, X, Y, fit_indices):
    # Portable prediction state; no pickle loading is needed to deploy the GP.
    np.savez_compressed(path, X=X, Y=Y, fit_indices=fit_indices, X_train=gp.X_train_,
                        alpha=gp.alpha_, length_scale=np.asarray(gp.kernel_.k1.length_scale),
                        noise_level=gp.kernel_.k2.noise_level)


def load_gp(path):
    with np.load(path) as d:
        X, alpha, ell = d['X_train'].copy(), d['alpha'].copy(), d['length_scale'].copy()
    def predict(x):
        diff = (np.asarray(x) - X) / ell
        return np.exp(-.5 * np.einsum('ij,ij->i', diff, diff)) @ alpha
    return predict
