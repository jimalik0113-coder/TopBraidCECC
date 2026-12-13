"""
One-click deterministic reproduction script for TopBraidCECC.

Runs:
  1. Automated pytest verification suite (53 exact algebraic, Kronecker/Pell, SDP, KBS, Ext-ARC, BdG/ULE, and table-audit tests)
  2. Tier 1 & Tier 2 exact algebra, Ising V_4/A_4 BFS, and Watrous SDP benchmarks
  3. Tier 3 KBS Fibonacci CECC-Kick (H, T, 100 Haar gates), 10D MITM, and CP^2 6-anyon [CNOT] Pareto
  4. Tier 4A 6-anyon Ribbon-Twist Ext-ARC, Theorem 5, Hybrid scaling, and 2D SDP Phase Diagram
  5. Tier 4B Microscopic 9-site & tri-junction Kitaev Y-junction BdG + 4D ULE + Digital Hardware tests
  6. Publication-grade vector PDF generation for all 10 manuscript figures (Fig. 1 - Fig. 10)
  7. Exact numerical consistency audit table
  8. Optional LaTeX PDF compilation if pdflatex + bibtex are available

Usage:
  python reproduce_all.py            # full end-to-end reproduction (~8 minutes)
  python reproduce_all.py --fast     # tests + figures + audit + PDF from saved data (~15 seconds)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_cmd(cmd: list[str], cwd: Path = ROOT, env: dict[str, str] | None = None) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(cwd), env=env)
    if res.returncode != 0:
        raise SystemExit(f"Command failed with exit code {res.returncode}: {' '.join(cmd)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all TopBraidCECC results, figures, and PDF.")
    parser.add_argument("--fast", action="store_true", help="Skip long Monte Carlo/SDP sweeps; re-run tests, figures, audit, and PDF.")
    parser.add_argument("--skip-pdf", action="store_true", help="Skip LaTeX PDF compilation.")
    args = parser.parse_args()

    py = sys.executable
    run_cmd([py, "-m", "pytest", "tests"])

    env = os.environ.copy()
    tinytex_bin = ROOT / ".tools" / "TinyTeX" / "bin" / "windows"
    if tinytex_bin.exists():
        env["PATH"] = str(tinytex_bin) + os.pathsep + env.get("PATH", "")

    if not args.fast:
        run_cmd([py, "scripts/run_tier1_tier2.py"])
        run_cmd([py, "scripts/run_tier3_fibonacci.py"])
        run_cmd([py, "scripts/run_tier4_ext_arc.py"])
        run_cmd([py, "scripts/run_tier4_microscopic.py"])
        run_cmd([py, "scripts/run_b4_liouville_benchmarks.py"])
        run_cmd([py, "scripts/run_extended_benchmarks.py"])
        run_cmd([py, "scripts/run_core_benchmarks.py"])
        run_cmd([py, "scripts/compute_dense_viz_data.py"])
    else:
        if not (ROOT / "data" / "b4_liouville_benchmarks.json").exists():
            run_cmd([py, "scripts/run_b4_liouville_benchmarks.py"])
        if not (ROOT / "data" / "extended_benchmarks.json").exists():
            run_cmd([py, "scripts/run_extended_benchmarks.py"])
        if not (ROOT / "data" / "core_benchmarks.json").exists():
            run_cmd([py, "scripts/run_core_benchmarks.py"])
        if not (ROOT / "data" / "dense_viz_cache.json").exists():
            run_cmd([py, "scripts/compute_dense_viz_data.py"])

    run_cmd([py, "scripts/export_latex_macros.py"])
    run_cmd([py, "scripts/make_figures.py"], env=env)
    run_cmd([py, "scripts/audit_numbers.py"])
    run_cmd([py, "scripts/audit_bibliography.py", "--offline"])

    if not args.skip_pdf:
        pdflatex_exe = shutil.which("pdflatex", path=env.get("PATH"))
        bibtex_exe = shutil.which("bibtex", path=env.get("PATH"))
        if pdflatex_exe and bibtex_exe:
            paper_dir = ROOT / "paper"
            run_cmd([pdflatex_exe, "-interaction=nonstopmode", "main.tex"], cwd=paper_dir, env=env)
            run_cmd([bibtex_exe, "main"], cwd=paper_dir, env=env)
            run_cmd([pdflatex_exe, "-interaction=nonstopmode", "main.tex"], cwd=paper_dir, env=env)
            run_cmd([pdflatex_exe, "-interaction=nonstopmode", "main.tex"], cwd=paper_dir, env=env)
        else:
            print("\n[Note] pdflatex/bibtex not found on PATH; skipping PDF compilation.")

    print("\n=== ALL REPRODUCTION STEPS COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
