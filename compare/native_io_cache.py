"""Bit-preserving, disk-backed reads for publisher H5 with multi-patch gzip chunks."""
import contextlib
import os
from pathlib import Path

import h5py
import numpy as np

from retrain_common import ROOT, read_json, sha256, write_json

CACHE_ROOT = ROOT / 'data/native_io_cache'


@contextlib.contextmanager
def cache_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            if stream.seek(0, 2) == 0:
                stream.write(b'0'); stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def ensure_cache(path, cache_root=None, expected_sha256=None):
    path = Path(path).resolve()
    with h5py.File(path, 'r') as source:
        keys = sorted(key for key in source if key.startswith('poisson_')
                      and isinstance(source[key], h5py.Dataset) and source[key].ndim == 3
                      and source[key].compression and source[key].chunks[0] > 1)
        if not keys or cache_root is False:
            return None
        digest = sha256(path)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError('Publisher H5 changed before building the read cache')
        folder = Path(cache_root or CACHE_ROOT) / digest
        folder.mkdir(parents=True, exist_ok=True)
        manifest_path = folder / 'manifest.json'
        with cache_lock(folder / 'cache.lock'):
            if not manifest_path.exists():
                print(f'Native I/O: caching {path.name}; original point values/order retained', flush=True)
                files = {}
                before = path.stat()
                for key in keys:
                    dataset = source[key]
                    destination = folder / (key + '.npy')
                    staged = folder / (key + '.npy.partial')
                    values = np.lib.format.open_memmap(staged, mode='w+', dtype=dataset.dtype,
                                                      shape=dataset.shape)
                    row_bytes = int(np.prod(dataset.shape[1:])) * dataset.dtype.itemsize
                    block = min(dataset.chunks[0], max(1, 16 * 1024**2 // row_bytes))
                    for start in range(0, len(dataset), block):
                        stop = min(start + block, len(dataset))
                        values[start:stop] = dataset[start:stop]
                    values.flush()
                    del values
                    staged.replace(destination)
                    files[key] = dict(shape=list(dataset.shape), dtype=dataset.dtype.str,
                                      sha256=sha256(destination), bytes=destination.stat().st_size)
                    print(f'Native I/O: cached {key}, {destination.stat().st_size / 1024**2:.1f} MiB', flush=True)
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError('Publisher H5 changed while building the read cache')
                write_json(manifest_path, dict(version=1, source_sha256=digest, files=files,
                    operation='H5 values copied without normalization, resampling, reordering or casting'))
            manifest = read_json(manifest_path)
            if (manifest.get('version') != 1 or manifest.get('source_sha256') != digest
                    or set(manifest.get('files', {})) != set(keys)):
                raise ValueError('Read cache provenance mismatch')
            for key in keys:
                info, dataset = manifest['files'][key], source[key]
                cached = folder / (key + '.npy')
                if (info['shape'] != list(dataset.shape) or info['dtype'] != dataset.dtype.str
                        or not cached.is_file() or sha256(cached) != info['sha256']):
                    raise ValueError(f'Read cache integrity failure: {cached}')
                array = np.load(cached, mmap_mode='r', allow_pickle=False)
                if list(array.shape) != info['shape'] or array.dtype.str != info['dtype']:
                    raise ValueError(f'Read cache header mismatch: {cached}')
                del array
        return dict(root=str(folder), manifest_sha256=sha256(manifest_path), **manifest)


class PublisherReader:
    def __init__(self, path, cache_root=None, expected_sha256=None):
        self.path = str(Path(path).resolve())
        self.report = ensure_cache(self.path, cache_root, expected_sha256) or dict(root=None, files={})
        self.file, self.datasets, self.arrays = None, {}, {}

    def read(self, key, index):
        if key in self.report['files']:
            if key not in self.arrays:
                self.arrays[key] = np.load(Path(self.report['root']) / (key + '.npy'),
                                           mmap_mode='r', allow_pickle=False)
            # Match H5 slicing ownership: augmentation must never mutate the cache.
            return np.array(self.arrays[key][index:index+1], copy=True)
        if self.file is None:
            self.file = h5py.File(self.path, 'r', rdcc_nbytes=1024*1024)
        if key not in self.datasets:
            self.datasets[key] = self.file[key]
        return self.datasets[key][index:index+1]

    def close(self):
        self.datasets.clear()
        if self.file is not None:
            self.file.close()
            self.file = None
        for array in self.arrays.values():
            array._mmap.close()
        self.arrays.clear()
