"""Offline: python real/run_blind.py. With --download rebuild the 15-frame material first."""
import argparse, os, sys, tempfile, subprocess, shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent

def main():
    if not __debug__:raise RuntimeError("Checks require python without -O")
    p=argparse.ArgumentParser()
    p.add_argument("--download",action="store_true",help="download only the 15 multi-view frames, poses and intrinsics")
    p.add_argument("--raw",type=Path,help="alternative pre-downloaded raw folder for 3 sequences")
    p.add_argument("--refit-only",action="store_true",help="use detached inputs already present")
    a=p.parse_args()
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",PYTHONUTF8="1")
    def run(script,*params,base=HERE):
        subprocess.run([sys.executable,"-B",script,*params],env=env,cwd=base,check=True)
    if a.download or a.raw:
        if a.refit_only:p.error("Choose rebuild or refit-only")
        run("capture.py",*(["--root",str(a.raw.resolve())] if a.raw else []),*(["--download"] if a.download else []))
    if not a.refit_only:
        if not (HERE/"patches"/"x.npy").is_file():p.error("Provide captures or pass --download once.")
        if not (HERE/"frozen.json.gz").is_file():p.error("Run extract.py and reproduce.py or use the offline package.")
        run("detach.py")
    dest=HERE/"results"/"blind";dest.mkdir(exist_ok=True,parents=True)
    # Logical separation, not an OS sandbox. Copy only three input arrays
    # and three corresponding lists. No masks, overlap labels or reference XYZ.
    with tempfile.TemporaryDirectory() as private:
        tmp=Path(private);(tmp/"detached").mkdir()
        for s in ("policy.py","language.py","blind.py"):shutil.copyfile(HERE/s,tmp/s)
        for s in ("train.npy","train.json","inputs.npy","requests.json","patch.npy","groups.json"):
            shutil.copyfile(HERE/"detached"/s,tmp/"detached"/s)
        run("blind.py",base=tmp)
        for f in (tmp/"results"/"blind").iterdir():shutil.copyfile(f,dest/f.name)
    run("score_blind.py");run("audit_blind.py");run("exhibit.py")
    print("PASS: blind training, separate scoring, replay and intervention checks.")
if __name__=="__main__":main()
