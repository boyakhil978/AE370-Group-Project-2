"""Regenerate every figure and number in the report.

Run from the repository root:  python -m studies.run_all
(about 20 minutes; the identification step caches its model grids in results/).
"""
import time

from studies import verification, dynamics, identification


def main():
    for name, module in (("verification", verification), ("dynamics", dynamics),
                         ("identification", identification)):
        start = time.time()
        print(f"=== {name} ===", flush=True)
        module.main()
        print(f"=== {name} done in {time.time() - start:.0f} s ===", flush=True)


if __name__ == "__main__":
    main()
