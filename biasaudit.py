#!/usr/bin/env python3
"""Compatibility wrapper for local execution.

Prefer:
  - `python -m biasaudit_bench ...`
  - `biasaudit-bench ...` (after installation)
"""

from biasaudit_bench.cli import main


if __name__ == "__main__":
    main()
