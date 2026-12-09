"""Shared deterministic seeds, file hashes and atomic JSON output for fluid tests."""
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    temporary.replace(path)


def sample_seed(sequence, frame):
    return int.from_bytes(hashlib.sha256(f'20261201|{sequence}|{frame}'.encode()).digest()[:4], 'little') % (2**31)
