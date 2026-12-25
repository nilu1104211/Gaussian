"""Validate both four-arm test tables and combine the two server result archives."""
import csv
import io
import math
from pathlib import Path, PurePosixPath
import tarfile
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("compare/phys-liquid-runs")
DOMAINS = {"weld": (82, 16, "equal frames"), "fluid": (732, 10, "equal sequences")}
ARMS = ("PU-CRN", "B_CD", "B", "Refine23")
METRICS = ("CD_x1000", "MCFE", "extent_RMSE_percent")


def checked_rows(domain, raw):
    frames, sequences, aggregation = DOMAINS[domain]
    table = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if tuple(r["model"] for r in table) != ARMS:
        raise ValueError(f"Unexpected model order or missing arms in {domain}")
    sites = {(int(r["min_sites"]), int(r["total_sites"])) for r in table}
    minimum, total = next(iter(sites))
    if len(sites) != 1 or not (717 <= minimum <= 1024 and frames*minimum <= total <= frames*1024):
        raise ValueError(f"Invalid joint site counts for {domain}")
    for r in table:
        scores = [float(r[k]) for k in METRICS]
        if (int(r["frames"]) != frames or int(r["sequences"]) != sequences
                or any(not math.isfinite(x) or x < 0 for x in scores)):
            raise ValueError(f"Invalid {domain} test scores for {r['model']}")
    return [dict(domain=domain, aggregation=aggregation, **r) for r in table]


def _merge(target, folder, domain, raw):
    source = folder / f"{domain}_ablation_results.tar.gz"
    prefix = folder.relative_to(ROOT).as_posix() + "/"
    summary = prefix + "test/summary.csv"
    seen = set()
    with tarfile.open(source, "r:gz") as archive:
        for member in archive:
            name = member.name
            path = PurePosixPath(name)
            if (not member.isfile() or not name.startswith(prefix) or name in seen
                    or path.as_posix() != name or ".." in path.parts or "\\" in name):
                raise ValueError(f"Invalid or duplicate member in {source}: {name}")
            seen.add(name)
            with archive.extractfile(member) as stream:
                if name == summary:
                    if stream.read() != raw:
                        raise ValueError(f"Stale test table in {source}")
                    stream.seek(0)
                target.addfile(member, stream)
    if summary not in seen:
        raise ValueError(f"Missing {summary} in {source}")


def main():
    out = ROOT / RUNS / "ablation-queue-v1"
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        combined = Path(tmp) / "summary.csv"
        package = Path(tmp) / "ablation_results.tar.gz"
        rows = []
        with tarfile.open(package, "w:gz", compresslevel=3) as target:
            for domain in DOMAINS:
                folder = ROOT / RUNS / f"{domain}-ablation-v1"
                raw = (folder / "test/summary.csv").read_bytes()
                rows.extend(checked_rows(domain, raw))
                _merge(target, folder, domain, raw)
            with combined.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            target.add(combined, arcname=(out / combined.name).relative_to(ROOT).as_posix())
        for item in (combined, package):
            item.replace(out / item.name)
            print("READY", out / item.name, flush=True)


if __name__ == "__main__":
    main()
