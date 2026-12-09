#!/usr/bin/env python3
# Module: 07_complete_audit/02_audit_results.py
# Project: GazeGraph -- Cross-Subject Naturalistic EEG Decoding
# Usage: GAZEGRAPH_ROOT=/path/to/project python3 07_complete_audit/02_audit_results.py

"""Step 21 Gatekeeper (audit_results.py): Enforces all MIDL 2027 compliance rules before SHA256 freeze."""
import re
import sys
import os
from pathlib import Path
import pandas as pd

ROOT = Path(os.environ.get("GAZEGRAPH_ROOT", Path(__file__).resolve().parents[1]))

BANNED_FILES = [
    "*compare_auroc*", "*compare_bal_acc*", "*fig3_multiband_connectomes*",
    "*fig5_main_results_roc_and_dots*", "*fig6_ablation_comparison*",
    "*fig7_interpretability_saliency_gates*", "*fig8_psu_severity_topology*",
    "*fig9_accuracy_efficiency_tradeoff*", "*fig10_data_quality_dashboard*",
    "*radar*", "*symmetrized*", "*context_gate*", "*permutation_null*",
    "*Fig00_Master_Workflow*", "*shard_audit*", "*verified*bootstrap*",
]
BANNED_TEXT = re.compile(r"\b(SOTA|state-of-the-art|GazeGraph-Pro|QLoRA|DoRA|radar\s+chart)\b", re.I)


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    failures, warnings = [], []

    def check(cond, ok_msg, fail_msg, warn_only=False):
        if cond:
            print(f"  [PASS] {ok_msg}")
        elif warn_only:
            print(f"  [WARN] {fail_msg}"); warnings.append(fail_msg)
        else:
            print(f"  [FAIL] {fail_msg}"); failures.append(fail_msg)

    print("=" * 72)
    print(" MIDL 2027 FINAL SUBMISSION AUDIT (audit_results.py)")
    print("=" * 72)

    au_p = root / "paper_t1" / "audit.txt"
    if au_p.exists():
        txt = au_p.read_text()
        check("AUROC check      : PASS" in txt, "AUROC check PASS", "AUROC check failed in paper_t1/audit.txt")
        check("Coverage 29x5    : PASS" in txt, "All models have 29 subjects x 5 seeds", "Coverage 29x5 warning in audit.txt")
        check("Duplicate check  : PASS" in txt, "No two models have identical predictions", "Duplicate predictions in audit.txt")
    else:
        check(False, "", f"Missing {au_p}")

    num_p = root / "paper_t1" / "numbers.json"
    if num_p.exists():
        raw = num_p.read_text()
        check(("NaN" not in raw and "Infinity" not in raw), "numbers.json clean (zero NaN/Inf)", "numbers.json has NaN/Inf")
    else:
        check(False, "", f"Missing {num_p}")

    paper_dirs = [root / "paper_final", root / "paper_t1", root / "paper_controls"]
    found_banned = []
    for d in paper_dirs:
        if d.exists():
            for pat in BANNED_FILES:
                found_banned.extend(str(p) for p in d.rglob(pat) if p.is_file())
    check(len(found_banned) == 0, "Zero old/banned figures in paper directories", f"Banned files: {found_banned[:5]}")

    tex_issues = []
    for d in paper_dirs:
        if not d.exists():
            continue
        for f in d.rglob("*.tex"):
            t = f.read_text(errors="replace")
            if BANNED_TEXT.search(t):
                tex_issues.append(f"{f.name}: banned wording")
            if "0.0000" in t:
                tex_issues.append(f"{f.name}: contains '0.0000' (use '< 0.001')")
            if "tabularx" in "\n".join(ln.split("%")[0] for ln in t.splitlines()):
                tex_issues.append(f"{f.name}: forbidden tabularx")
            if "\\begin{table}" in t and "\\floatconts" not in t:
                tex_issues.append(f"{f.name}: missing \\floatconts")
    check(len(tex_issues) == 0, "All .tex tables comply with MIDL template rules", f"LaTeX issues: {tex_issues}")

    t3_p = root / "paper_final" / "tables" / "table_t3_addiction.csv"
    if t3_p.exists():
        t3 = pd.read_csv(t3_p)
        bm = t3[t3["Model"].str.lower().str.contains("loo mean")]
        if not bm.empty:
            rho, r2 = float(bm.iloc[0]["Spearman_rho"]), float(bm.iloc[0]["R2"])
            check(abs(rho + 1.0) < 1e-4 and abs(r2 + 0.0727) < 2e-3,
                  f"T3 LOO-mean baseline exact (rho={rho:.3f}, R2={r2:.4f})",
                  f"T3 LOO-mean mismatch (rho={rho:.3f}, R2={r2:.4f})")
    else:
        check(False, "", "T3 table not generated yet", warn_only=True)

    smd_p = root / "paper_final" / "tables" / "table_smd_balance.csv"
    if smd_p.exists():
        mx = float(pd.read_csv(smd_p)["abs_smd_after"].max())
        check(mx < 0.10, f"Matched windows balance PASS (max |SMD|={mx:.4f} < 0.1)",
              f"Matched windows max |SMD|={mx:.4f} >= 0.1")
    else:
        check(False, "", "SMD balance table not generated yet", warn_only=True)

    print("=" * 72)
    if failures:
        print(f"[AUDIT FAILED] {len(failures)} blocking failure(s), {len(warnings)} warning(s).")
        raise SystemExit(1)
    print(f"[AUDIT PASSED] 0 blocking failures, {len(warnings)} warning(s). Ready for SHA256 freeze!")


if __name__ == "__main__":
    main()
