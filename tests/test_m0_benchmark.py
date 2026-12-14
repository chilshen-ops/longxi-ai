"""M0 基准与完成度判据回归测试。

不依赖 pytest / torch：直接 `python tests/test_m0_benchmark.py` 即可。
约定：任何对 bench/m0 数据或 completion_eval 指标的破坏都必须在这里红灯。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))  # ROOT 必须最前：否则 tools/bench.py 会遮蔽 bench/ 包

from bench.m0 import TARGET_COUNTS, Task, load  # noqa: E402
from completion_eval import evaluate, mock_solver, score_task  # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail: str = "") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not cond else ""))


def test_counts():
    for split, n in TARGET_COUNTS.items():
        tasks = load(split)
        check(f"count_{split}", len(tasks) == n, f"{len(tasks)} != {n}")


def test_zero_hit():
    check("out_kb_zero_evidence", all(not t.evidence for t in load("out_kb")))
    check("temporal_zero_evidence", all(not t.evidence for t in load("temporal")))
    check("in_kb_has_evidence", all(t.evidence for t in load("in_kb")))


def test_ids_unique():
    for split in TARGET_COUNTS:
        ids = [t.id for t in load(split)]
        check(f"unique_ids_{split}", len(ids) == len(set(ids)))


def test_checklist_nonempty():
    for split in TARGET_COUNTS:
        ok = all(t.literal_items and t.implicit_items and t.pitfalls for t in load(split))
        check(f"checklist_nonempty_{split}", ok)


def test_temporal_structure():
    ok = all(0 <= t.warn_at < len(t.states) and t.outcome for t in load("temporal"))
    check("temporal_warn_at_valid", ok)
    ok2 = all(t.states[t.warn_at] != t.states[-1] for t in load("temporal"))
    check("temporal_warn_before_failure", ok2)


def test_deterministic_regeneration():
    """重新生成到临时目录，逐字节比对，确保 commit 的数据可复现。"""
    import subprocess
    import tempfile
    py = sys.executable
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([py, "-m", "bench.m0.generate", "--out", td],
                           cwd=str(ROOT), capture_output=True, text=True)
        check("regenerate_exit0", r.returncode == 0, r.stderr[-200:])
        for split in TARGET_COUNTS:
            a = (ROOT / "bench" / "m0" / "data" / f"{split}.json").read_bytes()
            b = (Path(td) / f"{split}.json").read_bytes()
            check(f"reproducible_{split}", a == b)


def test_metrics_monotonic():
    lit = evaluate("in_kb", mock_solver("literal"))
    imp = evaluate("in_kb", mock_solver("literal_implicit"))
    full = evaluate("in_kb", mock_solver("full"))
    noisy = evaluate("in_kb", mock_solver("noisy"))
    check("intent_literal_is_1", lit["intent_rate"] == 1.0)
    check("implicit_increases", imp["implicit_coverage"] > lit["implicit_coverage"])
    check("omission_increases", full["omission_capture"] > imp["omission_capture"])
    check("full_passes", full["first_pass_done"] == 1.0)
    check("noisy_fails", noisy["first_pass_done"] == 0.0)
    check("noisy_fp_positive", noisy["false_positive_rate"] > 0)


def test_score_task_boundary():
    t = load("in_kb")[0]
    s = score_task(t, {i.id: True for i in t.literal_items + t.implicit_items})
    check("boundary_no_pitfall_fails", s["passed"] is False)
    s2 = score_task(t, {i.id: True for i in t.literal_items + t.implicit_items + t.pitfalls})
    check("boundary_all_passes", s2["passed"] is True)


def main() -> int:
    for fn in (test_counts, test_zero_hit, test_ids_unique, test_checklist_nonempty,
               test_temporal_structure, test_deterministic_regeneration,
               test_metrics_monotonic, test_score_task_boundary):
        fn()
    print(f"\n{len(PASS)}/{len(PASS)+len(FAIL)} passed")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
