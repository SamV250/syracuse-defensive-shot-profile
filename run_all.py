"""Run the whole pipeline in order and fail loudly. Usage: python3 run_all.py [--skip-ingest] [--teams 201 150]"""
import argparse
import re
import subprocess
import sys
import time

import results

DEFAULT_TEAMS = ["201", "150"]  # Oklahoma (next opponent as of the cutoff), Duke (ACC example)


def step(name, cmd):
    t = time.time()
    print(f"\n=== {name} ===", flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"step failed: {name}")
    print(f"--- {name} done in {time.time() - t:.0f}s", flush=True)


def pytest_counts(extra):
    r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", *extra], capture_output=True, text=True)
    print(r.stdout[-600:])
    passed = int((re.search(r"(\d+) passed", r.stdout) or [0, 0])[1])
    failed = int((re.search(r"(\d+) failed", r.stdout) or [0, 0])[1])
    return passed, failed, r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ingest", action="store_true")
    ap.add_argument("--teams", nargs="*", default=DEFAULT_TEAMS)
    a = ap.parse_args()
    py = sys.executable
    if not a.skip_ingest:
        step("ingest", [py, "ingest.py"])
    step("validate data", [py, "validate_data.py"])
    step("validate geometry", [py, "validate_geometry.py"])
    step("shot model", [py, "model.py"])
    step("adjusted effects", [py, "adjusted.py"])
    step("backtest", [py, "backtest.py"])
    step("scouting reports", [py, "report.py", *a.teams])
    step("report previews", [py, "render_previews.py"])
    step("independent verification", [py, "verify_independent.py"])
    # unit tests first (they do not read generated docs), then docs, then the full suite
    up, uf, _ = pytest_counts(["--ignore=tests/test_outputs_consistency.py"])
    n = subprocess.run([py, "-m", "pytest", "tests", "--collect-only", "-q", "-p", "no:cacheprovider"], capture_output=True, text=True).stdout
    collected = int((re.search(r"(\d+) tests? collected", n) or re.search(r"(\d+) tests", n))[1])
    results.update("tests", dict(unit_passed=up, unit_failed=uf, n_collected=collected))
    if uf:
        sys.exit("unit tests failed")
    step("docs", [py, "build_docs.py"])
    p, f, rc = pytest_counts([])
    if rc != 0:
        sys.exit("full test suite failed")
    print(f"\nALL DONE: {p} tests passed")


if __name__ == "__main__":
    main()
