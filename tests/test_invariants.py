"""
Mathematical and repository-integrity invariants for GazeGraph.
Runs in < 2 seconds with stdlib + numpy (used locally via make verify and in GitHub CI).
"""

import ast
import re
import unittest
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SELF_FILE = Path(__file__).resolve()


def causal_pool_m3(logits: np.ndarray, m: int = 3) -> np.ndarray:
    """Reference past-only causal temporal pooling over {t-m+1, ..., t}."""
    out = np.empty_like(logits, dtype=np.float64)
    for t in range(len(logits)):
        start = max(0, t - m + 1)
        out[t] = float(np.mean(logits[start : t + 1]))
    return out


def calibrate_r4_median_iqr(scores: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Reference unsupervised per-person R4 scaling: (s - median) / IQR."""
    med = float(np.median(scores))
    q75, q25 = np.percentile(scores, [75.0, 25.0])
    iqr = max(float(q75 - q25), eps)
    return (scores - med) / iqr


class TestGazeGraphInvariants(unittest.TestCase):
    def test_causal_pooling_strictly_past_only(self):
        rng = np.random.default_rng(42)
        seq = rng.normal(0.0, 1.0, size=40)
        base = causal_pool_m3(seq, m=3)
        perturbed = seq.copy()
        perturbed[16:] += 50.0
        after = causal_pool_m3(perturbed, m=3)
        np.testing.assert_array_equal(base[:16], after[:16])

    def test_r4_affine_subject_shift_invariance(self):
        rng = np.random.default_rng(7)
        phone = rng.normal(1.2, 0.4, size=117)
        video = rng.normal(-1.2, 0.4, size=57)
        raw = np.concatenate([phone, video])
        shifted = 2.75 * raw + 6.40
        np.testing.assert_allclose(
            calibrate_r4_median_iqr(raw),
            calibrate_r4_median_iqr(shifted),
            rtol=1e-6,
            atol=1e-6,
        )

    def test_all_python_scripts_ast_and_pure_ascii(self):
        py_files = [
            p for p in sorted(REPO_ROOT.rglob("*.py"))
            if ".git" not in p.parts and "venv" not in p.parts
        ]
        self.assertGreater(len(py_files), 0, "No Python scripts found in repository")
        for pf in py_files:
            raw = pf.read_text(encoding="ascii")
            ast.parse(raw, filename=str(pf))

    def test_zero_hardcoded_home_paths(self):
        path_re = re.compile(r"(/home/[A-Za-z0-9_.-]+/|C:\\Users\\[A-Za-z0-9_.-]+\\)")
        for p in sorted(REPO_ROOT.rglob("*")):
            if not p.is_file() or p.resolve() == SELF_FILE or ".git" in p.parts:
                continue
            if p.suffix.lower() in (".png", ".pdf", ".svg", ".jpg", ".jpeg", ".gif"):
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = path_re.search(txt)
            self.assertIsNone(m, f"Hardcoded local path found in {p.relative_to(REPO_ROOT)}")

    def test_canonical_config_present(self):
        cfg = REPO_ROOT / "configs" / "default.yaml"
        self.assertTrue(cfg.is_file(), "configs/default.yaml is missing")
        content = cfg.read_text(encoding="ascii")
        for expected in ("participants: 29", "active_eeg_channels: 63", "parameters: 123025", "causal_temporal_pooling_M: 3"):
            self.assertIn(expected, content)


if __name__ == "__main__":
    unittest.main()
