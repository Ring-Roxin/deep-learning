"""Audit the paper using either offline training or completed RGB-D results."""
from pathlib import Path
import argparse
import os
import subprocess
import sys


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-results", action="store_true",
                        help="Use the outputs of the full RGB-D pipeline instead of the offline package.")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1")

    def run(*command):
        print("Running", *command, flush=True)
        subprocess.run([sys.executable, *command], check=True, cwd=base, env=env)

    if not args.from_results:
        needed = ("frozen.json.gz", "reference_metrics.json", "reference_visibility.json")
        if not all((base / "real" / name).is_file() for name in needed):
            parser.error("Offline cache missing. Follow real/README.md (Windows: real/run.cmd), "
                         "then run python verify_all.py --from-results.")
        run("real/offline.py")
    run("real/extend.py")
    run("real/study.py")
    run("real/display_test.py")
    run("real/audit_study.py")
    run("real/explore.py")
    run("check_figures.py", "real/results")
    run("verify_extra.py", "real/results")
    print("PASS. Figure data, held-out rotations, threshold curves and inference filters verified.")


if __name__ == "__main__":
    main()
