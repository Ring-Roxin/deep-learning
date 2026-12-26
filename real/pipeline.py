"""Run from any directory. The public replay check needs only Python 3.12."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

from check_replay import main as check_replay, read_replay

ROOT = Path(__file__).resolve().parent
# Run each stage in its own interpreter. Visual inference releases its memory
# before preference training, and the scoring program starts only after training.
MAIN = [
    ("extract.py", "--resume"), ("reproduce.py",), ("visibility.py",),
    ("audit.py",), ("control.py",), ("verify10.py",), ("robustness.py",),
    ("extend.py",), ("study.py",), ("display_test.py",),
    ("audit_study.py",), ("explore.py",), ("gallery.py",),
]
AUDIT = [("../check_figures.py", "results"), ("../verify_extra.py", "results")]


def trace(query):
    """Display actual held-out gate decisions, including unsuccessful proposals."""
    _, study = read_replay()
    if not 0 <= query < len(study["tasks"]):
        raise ValueError(f"查询序号范围为 0 至 {len(study['tasks']) - 1}")
    frame, instruction = study["tasks"][query]
    print(f"划分 A，种子 11，训练查询 #{query}  {frame}  {instruction}")
    print("分支        轮次   首选 / 备选      两项点集 IoU      偏好      整轮验证 mIoU    决定")
    for method in ("M1", "reset", "disable"):
        for row in study["runs"][method]:
            first, _, _, other, a, b = row["pairs"][query]
            preference = "平局" if abs(a - b) <= 1e-6 else f"V{int(first if a > b else other)}"
            decision = "保留" if row["accepted"] else "回退"
            print(f"{method:<10} R{row['round']:<2}   V{int(first)} / V{int(other)}"
                  f"      {a:.4f} / {b:.4f}   {preference:<3}      "
                  f"{row['val_old']:.2%} → {row['val_trial']:.2%}   {decision}")
    print("M1 保留记忆。reset 在第 5 轮后清空并重建记忆，disable 同时停止使用记忆。")
    print("偏好由当前查询产生，保留或回退由整轮验证集的结果决定。")


def run(stages):
    env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1")
    env.setdefault("OMP_NUM_THREADS", "3")
    for i, stage in enumerate(stages, 1):
        print(f"[{i}/{len(stages)}] {' '.join(stage)}", flush=True)
        subprocess.run([sys.executable, "-B", "-u", *stage], check=True, cwd=ROOT, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["check", "trace", "main", "verify", "blind", "all"])
    parser.add_argument("--query", type=int, default=27, help="trace only: 0 to 222")
    parser.add_argument("--cached", action="store_true",
                        help="blind only: reuse previously extracted multi-view features")
    args = parser.parse_args()
    if args.cached and args.task != "blind":
        parser.error("--cached is only available for blind")
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Run without -O or PYTHONOPTIMIZE to enable all checks.")
    if args.task == "check":
        return check_replay()
    if args.task == "trace":
        return trace(args.query)
    if args.task in ("blind", "verify") and not (ROOT / "frozen.json.gz").is_file():
        parser.error("Run the main experiment first: python pipeline.py main")
    if args.task == "verify":
        run([("../verify_all.py", "--from-results")])
        return
    if args.task in ("main", "all"):
        run(MAIN + AUDIT)
        print("PASS main experiment and paper checks. Open real/replay.html")
    if args.task in ("blind", "all"):
        stage = ("run_blind.py",) if args.cached else ("run_blind.py", "--download")
        run([stage])
        print("PASS proxy experiments. Open real/results/blind/lab.html")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"Stopped at {' '.join(exc.cmd[3:])} (exit {exc.returncode}). See error above.")
    except (OSError, ValueError) as exc:
        sys.exit(f"Unable to run experiment: {exc}")
