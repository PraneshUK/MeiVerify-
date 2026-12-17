#!/usr/bin/env python
"""Run every module's built-in self-test as one smoke-test suite.

Each core module exercises its key paths under `if __name__ == "__main__"`
(forensic-stack shape, model forward-pass + classifier-encoder remap, synthetic
tamper generation, tile sampling, group-split leakage, mask->token attribution,
style-outlier catch, merged-box splitting). Individually those only run when you
remember to invoke that file; this runner executes them all in subprocesses and
exits non-zero if any fails, so a regression in one module surfaces on a single
command (and gives CI something to call).

    python run_tests.py
"""

import os
import subprocess
import sys

# forensics/model first (cheapest deps validated early); the rest build on them.
MODULES = ["forensics.py", "model.py", "dataset.py", "attribution.py",
           "convert_annotations.py", "check_forensic_validity.py",
           "make_real_dataset.py", "evaluate.py"]


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    failures = []
    for name in MODULES:
        print(f"=== {name} ===", flush=True)
        result = subprocess.run([sys.executable, os.path.join(root, name)])
        if result.returncode != 0:
            failures.append(name)
        print(flush=True)

    if failures:
        print(f"FAILED ({len(failures)}/{len(MODULES)}): {', '.join(failures)}")
        sys.exit(1)
    print(f"all {len(MODULES)} module self-tests passed")


if __name__ == "__main__":
    main()
