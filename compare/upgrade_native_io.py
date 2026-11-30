"""Explicit, narrowly pinned I/O-only checkpoint compatibility migration."""
import argparse
import contextlib
import json
import os
import shutil
import time
from pathlib import Path

from retrain_common import ROOT, read_json, sha256, write_json

RULE_PATH = Path(__file__).with_name('native_io_upgrade_20261130.json')


def check_io_sources(previous, current):
    rules = read_json(RULE_PATH)['files']
    changed = sorted(key for key in set(previous) | set(current) if previous.get(key) != current.get(key))
    if not changed:
        return []
    if set(changed) != set(rules):
        raise ValueError(f'I/O upgrade rejected: unexpected source changes: {changed}')
    for name, rule in rules.items():
        if previous.get(name) not in rule['before'] or current.get(name) not in rule['after']:
            raise ValueError(f'I/O upgrade rejected: unapproved source version: {name}')
    return changed


def verify_resume_sources(record, current):
    if record['sources'] == current:
        return
    if (record.get('io_resume_sources') != current
            or record.get('io_upgrade', {}).get('rule_sha256') != sha256(RULE_PATH)):
        raise ValueError('Native run/checkpoint code differs; an explicit verified I/O upgrade is required')
    check_io_sources(record['sources'], current)


def backup(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f'Refusing to replace the original backup: {target}')
    staged = target.with_suffix(target.suffix + '.partial')
    shutil.copyfile(source, staged)
    if sha256(staged) != sha256(source):
        raise ValueError(f'Backup verification failed: {source}')
    staged.replace(target)


def ensure_workers_stopped(run_dir, proc_root=Path('/proc')):
    run_dir = Path(run_dir).resolve()
    for process in proc_root.glob('[0-9]*'):
        try:
            args = [item.decode(errors='replace') for item in (process/'cmdline').read_bytes().split(b'\0') if item]
            if '--config' not in args or not any(Path(item).name == 'native_training_worker.py' for item in args):
                continue
            config = Path(args[args.index('--config')+1])
            if not config.is_absolute():
                config = (process/'cwd').resolve()/config
            if config.resolve().is_relative_to(run_dir):
                raise RuntimeError(f'Training worker {process.name} is still running for {run_dir}')
        except (OSError, IndexError):
            continue


def upgrade_run(run_dir, current=None, apply=False):
    import torch
    from native_training_protocol import runtime_sources
    from native_io_cache import ensure_cache

    run_dir = Path(run_dir).resolve()
    run_file = run_dir/'run.json'
    manifest = read_json(run_file)
    current = current if current is not None else runtime_sources()
    changed = check_io_sources(manifest['sources'], current)
    pending, data = [], {}
    for config in manifest.get('jobs', []):
        folder = Path(config['output'])
        if (folder/'config.json').exists() and read_json(folder/'config.json') != config:
            raise ValueError(f'Job configuration differs: {folder}')
        status = read_json(folder/'status.json') if (folder/'status.json').exists() else {}
        if status.get('status') == 'completed':
            continue
        data[config['data']['training_h5']] = config['data']['training_h5_sha256']
        checkpoint = folder/'last.pth'
        if not checkpoint.exists():
            continue
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['config'] != config:
            raise ValueError(f'Checkpoint configuration differs: {checkpoint}')
        if saved['sources'] != current:
            check_io_sources(saved['sources'], current)
            pending.append(dict(path=str(checkpoint), epoch=saved['epoch'], global_step=saved['global_step']))
        del saved
    result = dict(changed_sources=changed, checkpoints=pending, mode='apply' if apply else 'check')
    if not apply or not changed:
        return result
    # Cache preparation changes storage only. The original H5 files stay intact.
    caches = [ensure_cache(path, expected_sha256=digest) for path, digest in data.items()]
    result['read_caches'] = [item for item in caches if item]
    run_backup = run_dir/'io_upgrade_20261130/run.before.json'
    if not run_backup.exists():
        backup(run_file, run_backup)
    rule_sha = sha256(RULE_PATH)
    for item in pending:
        path = Path(item['path'])
        saved = torch.load(path, map_location='cpu', weights_only=False)
        archive = path.parent/'io_upgrade_20261130/last.before.pth'
        if not archive.exists():
            if saved.get('io_upgrade'):
                raise ValueError(f'Original checkpoint backup is missing: {archive}')
            backup(path, archive)
        elif saved.get('io_upgrade', {}).get('original_checkpoint_sha256', sha256(path)) != sha256(archive):
            raise ValueError(f'Original checkpoint backup differs: {archive}')
        old_manifest = path.parent/'manifest.json'
        archived_manifest = path.parent/'io_upgrade_20261130/manifest.before.json'
        if old_manifest.exists() and not archived_manifest.exists():
            backup(old_manifest, archived_manifest)
        # Keep original sources and all tensors/RNG/optimizer/config unchanged.
        # This extra compatibility record is accepted only by the pinned rule.
        saved['io_resume_sources'] = current
        saved['io_upgrade'] = dict(rule_sha256=rule_sha,
            original_checkpoint_sha256=sha256(archive), original_checkpoint_backup=str(archive),
            change='Verified publisher read cache; no model/loss/data/seed/batch/schedule change')
        staged = path.with_suffix('.pth.io-partial')
        torch.save(saved, staged)
        staged.replace(path)
        del saved
    manifest['io_resume_sources'] = current
    manifest['io_upgrade'] = dict(rule_sha256=rule_sha, run_before_sha256=sha256(run_backup),
        run_before_backup=str(run_backup), report=result)
    write_json(run_file, manifest)
    write_json(run_dir/'io_upgrade_20261130/report.json', manifest['io_upgrade'])
    return result


@contextlib.contextmanager
def training_lock():
    if os.name != 'posix':
        raise RuntimeError('--apply is intended for the Linux training server')
    import fcntl
    path = ROOT/'compare/.pugaussian-runtime/training.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        deadline = time.monotonic()+10
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError('Training queue is still running; stop its current worker before applying the I/O upgrade')
                time.sleep(.2)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--apply', action='store_true', help='Back up and record only the pinned I/O-compatible sources')
    args = parser.parse_args()
    with training_lock() if args.apply else contextlib.nullcontext():
        if args.apply:
            ensure_workers_stopped(args.run_dir)
        result = upgrade_run(args.run_dir, apply=args.apply)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
