"""Run every exploration simulation (explore_demo.py --strategy all, on every
map, with flat and patched terrain) and save its figures and animations in
one command.

Each job runs explore_demo.py with --save in its own process, so the
demo keeps working on its own and several jobs can run at once.

Run (from the repo root or from src/):
    python src/run_all.py                  # everything, saved to results/
    python src/run_all.py --no-gif         # still PNGs only (fast)
    python src/run_all.py --jobs 2         # limit how many run at once
    python src/run_all.py --only map1      # only jobs whose name contains "map1"
    python src/run_all.py --list           # show the jobs without running them
    python src/run_all.py --out .          # overwrite the figures in the repo root
"""
import argparse
import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)


def build_jobs(out, gifs, cells_per_frame):
    """List of (name, argv) pairs; argv paths for outputs are absolute."""
    n_maps = len(glob.glob(os.path.join(SRC, "sample maps", "*.png")))
    o = lambda name: os.path.join(out, name)
    jobs = []

    for m in range(n_maps):
        for terrain, suffix in (("flat", ""), ("patches", "_terrain")):
            base = ["explore_demo.py", "--strategy", "all", "--map", str(m), "--terrain", terrain]
            stem = f"map{m}{suffix}"
            jobs.append((f"explore {stem} png", base + ["--save", o(stem + ".png")]))
            if gifs:
                jobs.append((f"explore {stem} gif", base + ["--save", o(stem + ".gif"),
                                                            "--cells-per-frame", str(cells_per_frame)]))
    return jobs


def run(name, argv, log_dir):
    env = dict(os.environ, MPLBACKEND="Agg")  # never open a window
    log = os.path.join(log_dir, name.replace(" ", "_") + ".log")
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call([sys.executable] + argv, cwd=SRC, env=env, stdout=f, stderr=subprocess.STDOUT)
    return name, rc, time.time() - t0, log


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"), help="output folder (default results/)")
    ap.add_argument("--no-gif", action="store_true", help="skip the animations, which take minutes each")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="jobs run at once (default: CPU count)")
    ap.add_argument("--only", default=None, help="only run jobs whose name contains this text")
    ap.add_argument("--cells-per-frame", type=int, default=8, help="for the comparison GIFs (default 8)")
    ap.add_argument("--list", action="store_true", help="print the jobs and exit")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    jobs = build_jobs(out, not args.no_gif, args.cells_per_frame)
    if args.only:
        jobs = [j for j in jobs if args.only in j[0]]
    if args.list:
        for name, argv in jobs:
            print(f"{name:28s} python {' '.join(argv)}")
        sys.exit(0)

    log_dir = os.path.join(out, "logs")
    os.makedirs(log_dir, exist_ok=True)
    print(f"running {len(jobs)} jobs, {args.jobs} at a time -> {out}")
    t0, failed = time.time(), []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run, name, argv, log_dir) for name, argv in jobs]
        for fut in as_completed(futures):
            name, rc, dt, log = fut.result()
            print(f"  {'ok  ' if rc == 0 else 'FAIL'} {name:28s} {dt:6.1f}s")
            if rc:
                failed.append((name, log))
    print(f"done in {time.time() - t0:.0f}s, {len(jobs) - len(failed)}/{len(jobs)} ok")
    for name, log in failed:
        print(f"  see {log} for {name}")
    sys.exit(1 if failed else 0)
