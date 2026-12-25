"""Coordinate the existing foreground launchers. Only one domain may use the GPU at a time."""
import fcntl
from hashlib import sha256
import json
import shutil
import subprocess

from fluid_ablation.references import PROCESSED, REFERENCES, verified
from . import report

RUNS = report.ROOT / report.RUNS
OUT = RUNS / "ablation-queue-v1"


def progress(stage, **details):
    state = dict(stage=stage, **details)
    tmp = OUT / "status.json.part"
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUT / "status.json")
    print("QUEUE", stage, details, flush=True)


def finished(domain):
    folder = RUNS / f"{domain}-ablation-v1"
    status = folder / "status.json"
    package = folder / f"{domain}_ablation_results.tar.gz"
    summary = folder / "test/summary.csv"
    if not all(p.is_file() for p in (status, package, summary)):
        return False
    rec = json.loads(status.read_text(encoding="utf-8-sig"))
    if rec.get("stage") != "completed" or rec.get("sha256") != sha256(package.read_bytes()).hexdigest():
        return False
    report.checked_rows(domain, summary.read_bytes())
    return True


def check_fluid_inputs():
    # Verify the small frozen checkpoints early, before spending hours on weld.
    for name in REFERENCES:
        print("Verified", name, verified(name), flush=True)
    patches = PROCESSED / "training_patches_256_1024_v1"
    for path in (patches/"manifest.json", patches/"train.h5", patches/"val.h5",
                 PROCESSED/"val_full_boundary_2048_8192_v1/sample_manifest.csv"):
        if not path.is_file():
            raise FileNotFoundError(path)


def run_weld_first():
    # Block a simultaneous standalone fluid run while weld occupies the GPU.
    folder = RUNS / "fluid-ablation-v1"
    folder.mkdir(exist_ok=True)
    with (folder/".launch.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            progress("waiting", domain="fluid", log=str(folder/"run.log"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        launch("weld")


def launch(domain):
    folder = RUNS / f"{domain}-ablation-v1"
    folder.mkdir(exist_ok=True)
    log = folder / "run.log"
    # An already-started standalone launcher holds this lock until its process exits.
    with (folder/".launch.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            progress("waiting", domain=domain, log=str(log))
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not finished(domain):
                raise RuntimeError(f"Existing {domain} job exited without a verified result. Check {log}")
            return
        if finished(domain):
            progress("reusing", domain=domain)
            return

    progress("running", domain=domain, log=str(log))
    # No --background here. The second launcher starts only after the first has exited successfully.
    with log.open("a", encoding="utf-8") as mirror, subprocess.Popen(
        ["bash", f"{domain}_ablation/start.sh"], cwd=report.ROOT, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace"
    ) as worker:
        for line in worker.stdout:
            mirror.write(line)
            mirror.flush()
            print(line, end="", flush=True)
        code = worker.wait()
    if code or not finished(domain):
        raise RuntimeError(f"{domain} did not complete successfully (exit {code}). Check {log}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    step = "checking"
    try:
        progress(step, free_MiB=shutil.disk_usage(OUT).free // 2**20)
        if not finished("fluid"):
            try:
                check_fluid_inputs()
            except FileNotFoundError as exc:
                print("WARNING: restore this file before fluid starts:", exc, flush=True)
        step = "weld"
        run_weld_first()
        step = "fluid"
        launch(step)
        step = "packaging"
        progress(step)
        report.main()
        progress("completed", archive=str(OUT/"ablation_results.tar.gz"))
    except BaseException as exc:
        progress("failed", step=step, error=repr(exc))
        raise


if __name__ == "__main__":
    main()
