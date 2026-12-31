"""
regression.py  -  Phase 5: run every UVM test with several seeds, one summary table.

Compiles the UVM testbench once, then runs each (test, images, seed) entry in
xsim, saves a log per run, reads the results out of the logs, and prints:

    test         seed  images  aborted  mismatch  accuracy  cov%   UVM_ERR  SVA  time   result
    mnist_test      1     200        0         0  197/200   ...         0    0   1m02s  PASS

It also writes build/uvm/regression_report.md (handy for the README).

Run from the repo root (Vivado's bin folder must be on PATH):
    python scripts/regression.py            # full regression
    python scripts/regression.py --quick    # same tests, 1/5 the images
Exit code is 0 only if every run passes.
"""

import argparse
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM_DIR = os.path.join(ROOT, "build", "uvm", "sim")
LOG_DIR = os.path.join(ROOT, "build", "uvm", "logs")

# (test name, number of images, seed)
RUNS = [
    ("mnist_test",  200, 1),
    ("random_test", 100, 1),
    ("random_test", 100, 2),
    ("reset_test",   60, 1),
    ("reset_test",   60, 2),
    ("reset_test",   60, 3),
    ("full_test",  1000, 1),
]


def sh(cmd, log_path=None):
    """Run a command through the shell (needed on Windows for xvlog.bat etc.)."""
    if log_path:
        with open(log_path, "w") as f:
            return subprocess.run(cmd, shell=True, cwd=SIM_DIR, stdout=f, stderr=subprocess.STDOUT).returncode
    return subprocess.run(cmd, shell=True, cwd=SIM_DIR).returncode


def compile_tb():
    with open(os.path.join(ROOT, "tb", "uvm", "uvm_files.f")) as f:
        files = [os.path.join(ROOT, line.strip()) for line in f if line.strip()]
    quoted = " ".join(f'"{p}"' for p in files)
    print("Compiling (xvlog + xelab, single-threaded) ...")
    log = os.path.join(LOG_DIR, "compile.log")
    rc = sh(f"xvlog -sv -L uvm {quoted}", log)
    if rc == 0:
        with open(log, "a") as f:
            f.write("\n")
        rc = sh("xelab tb_top -L uvm -s uvm_sim -timescale 1ns/1ps -mt off",
                os.path.join(LOG_DIR, "elab.log"))
    if rc != 0:
        print(f"COMPILE FAILED - see {LOG_DIR}")
        sys.exit(1)


def num(pattern, text, default=None):
    m = re.search(pattern, text)
    return m.group(1) if m else default


def run_one(test, n, seed):
    log = os.path.join(LOG_DIR, f"{test}_n{n}_s{seed}.log")
    # Quotes around NAME=value matter on Windows (cmd splits arguments at '=')
    cmd = (f'xsim uvm_sim -R -sv_seed {seed} -testplusarg "UVM_TESTNAME={test}" '
           f'-testplusarg "N={n}" -testplusarg UVM_NO_RELNOTES')
    t0 = time.time()
    sh(cmd, log)
    secs = time.time() - t0
    text = open(log, errors="replace").read()

    r = dict(test=test, seed=seed, n=n, secs=secs, log=log)
    r["checked"]  = int(num(r"Images checked\s*:\s*(\d+)", text, -1))
    r["mismatch"] = int(num(r"Images mismatched\s*:\s*(\d+)", text, -1))
    r["aborted"]  = int(num(r"Images aborted\s*:\s*(\d+)", text, 0))
    r["accuracy"] = num(r"Accuracy \(labeled\)\s*:\s*(\d+ / \d+)", text, "-").replace(" ", "")
    r["cov"]      = num(r"overall ([\d.]+)%", text, "-")
    r["rst_cov"]  = num(r"Reset coverage[^:]*:\s*([\d.]+)%", text, "-")
    r["uvm_err"]  = int(num(r"UVM_ERROR\s*:\s*(\d+)", text, -1))
    r["uvm_fat"]  = int(num(r"UVM_FATAL\s*:\s*(\d+)", text, -1))
    r["sva"]      = len(re.findall(r"\[SVA\]", text))   # assertion failures (also counted in UVM_ERROR)
    r["pass"] = ("RESULT: PASS" in text and r["uvm_err"] == 0 and r["uvm_fat"] == 0
                 and r["sva"] == 0 and r["mismatch"] == 0)
    return r


def fmt_time(s):
    return f"{int(s // 60)}m{int(s % 60):02d}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="use 1/5 of the images")
    ap.add_argument("--no-compile", action="store_true", help="reuse the last build")
    args = ap.parse_args()

    os.makedirs(SIM_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    if not args.no_compile:
        compile_tb()

    header = (f"{'test':12s} {'seed':>4s} {'images':>6s} {'aborted':>7s} {'mismatch':>8s} "
              f"{'accuracy':>9s} {'cov%':>5s} {'rst%':>5s} {'UVM_ERR':>7s} {'SVA':>3s} "
              f"{'time':>6s}  result")
    print(header)
    print("-" * len(header))
    results = []
    for test, n, seed in RUNS:
        if args.quick:
            n = max(10, n // 5)
        r = run_one(test, n, seed)
        results.append(r)
        print(f"{r['test']:12s} {r['seed']:4d} {r['checked']:6d} {r['aborted']:7d} {r['mismatch']:8d} "
              f"{r['accuracy']:>9s} {r['cov']:>5s} {r['rst_cov']:>5s} {r['uvm_err'] + r['uvm_fat']:7d} "
              f"{r['sva']:3d} {fmt_time(r['secs']):>6s}  {'PASS' if r['pass'] else 'FAIL  <- ' + r['log']}",
              flush=True)

    n_pass = sum(r["pass"] for r in results)
    total_imgs = sum(max(r["checked"], 0) for r in results)
    total_abort = sum(r["aborted"] for r in results)
    print("-" * len(header))
    print(f"{n_pass} / {len(results)} runs passed; {total_imgs} images checked, "
          f"{total_abort} reset mid-image; {fmt_time(sum(r['secs'] for r in results))} total")

    # Markdown copy for the README
    md = os.path.join(ROOT, "build", "uvm", "regression_report.md")
    with open(md, "w") as f:
        f.write("| Test | Seed | Images checked | Reset mid-image | Mismatches | Accuracy | "
                "Coverage | Reset coverage | UVM errors | SVA failures | Result |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in results:
            f.write(f"| {r['test']} | {r['seed']} | {r['checked']} | {r['aborted']} | {r['mismatch']} | "
                    f"{r['accuracy']} | {r['cov']}% | {r['rst_cov']}% | {r['uvm_err'] + r['uvm_fat']} | "
                    f"{r['sva']} | {'PASS' if r['pass'] else 'FAIL'} |\n")
    print(f"Report: {md}")
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
