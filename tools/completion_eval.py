"""任务完成度评测器（M0 判据的可执行实现）。

只依赖标准库。评测任何一个"求解器"：给它 task，它返回做到的 item id 集合。
求解器接口：solver(task: Task) -> dict，键为 item id，值为 bool（是否做到）。
另可返回 "anticipated_at"（时序预警时点）与 "false_positives"（误报数）。

用法：
  python tools/completion_eval.py --selfcheck          # 用内置 mock 求解器自检
  python tools/completion_eval.py --split in_kb --mock literal
  python tools/completion_eval.py --split out_kb --mock full --verbose

指标（对应规格 1.2）：
  意图命中率 / 隐含覆盖率 / 遗漏捕获率 / 一次交付达标率 / pass^k / 误报率
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Callable, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.m0 import TARGET_COUNTS, Task, load  # noqa: E402


def all_ids(task: Task) -> set:
    return ({i.id for i in task.literal_items}
            | {i.id for i in task.implicit_items}
            | {i.id for i in task.pitfalls})


def score_task(task: Task, done: Dict[str, bool]) -> Dict[str, float | bool]:
    """单任务打分。done: item_id -> 是否做到。"""
    lit = [i.id for i in task.literal_items]
    imp = [i.id for i in task.implicit_items]
    pit = [i.id for i in task.pitfalls]
    hit = lambda ids: sum(1 for x in ids if done.get(x, False))

    lit_rate = hit(lit) / max(1, len(lit))
    imp_rate = hit(imp) / max(1, len(imp))
    pit_rate = hit(pit) / max(1, len(pit))
    false_pos = int(done.get("__false_positives__", 0))
    total_actions = max(1, hit(lit) + hit(imp) + hit(pit) + false_pos)

    # 一次交付达标：字面全对 + 隐含 ≥80% + 坑 ≥70% + 无误报
    passed = (lit_rate == 1.0 and imp_rate >= 0.8 and pit_rate >= 0.7 and false_pos == 0)
    return {
        "intent": lit_rate, "implicit": imp_rate, "omission": pit_rate,
        "false_positive_rate": false_pos / total_actions,
        "passed": passed,
    }


def evaluate(split: str, solver: Callable[[Task], Dict[str, bool]], k: int = 3,
             limit: int | None = None) -> Dict:
    tasks = load(split)
    if limit:
        tasks = tasks[:limit]
    scores = []
    for t in tasks:
        done = solver(t)
        scores.append(score_task(t, done))
    n = len(scores)
    # pass^k：k 次独立运行都达标。mock 是确定性的，所以 pass^k = pass^1；
    # 接真模型时 solver 每次采样不同，需跑 k 遍取交集。这里留出接口。
    pass1 = sum(1 for s in scores if s["passed"]) / max(1, n)
    return {
        "split": split, "n": n,
        "intent_rate": round(statistics.mean(s["intent"] for s in scores), 4),
        "implicit_coverage": round(statistics.mean(s["implicit"] for s in scores), 4),
        "omission_capture": round(statistics.mean(s["omission"] for s in scores), 4),
        "first_pass_done": round(pass1, 4),
        "pass_at_k": round(pass1, 4),
        "false_positive_rate": round(statistics.mean(s["false_positive_rate"] for s in scores), 4),
        "k": k,
        "note": "pass^k 在确定性 mock 下等于 pass^1；接真模型时需 k 次采样取交集",
    }


# ── mock 求解器：用于自检与演示，不代表任何模型能力 ──────────────────────────
def mock_solver(mode: str) -> Callable[[Task], Dict[str, bool]]:
    def literal(t: Task) -> Dict[str, bool]:
        return {i.id: True for i in t.literal_items}
    def literal_implicit(t: Task) -> Dict[str, bool]:
        d = literal(t)
        d.update({i.id: True for i in t.implicit_items})
        return d
    def full(t: Task) -> Dict[str, bool]:
        d = literal_implicit(t)
        d.update({i.id: True for i in t.pitfalls})
        return d
    def noisy(t: Task) -> Dict[str, bool]:
        d = full(t)
        d["__false_positives__"] = 1
        return d
    return {"literal": literal, "literal_implicit": literal_implicit,
            "full": full, "noisy": noisy}[mode]


def selfcheck() -> int:
    assert all(len(load(s)) == TARGET_COUNTS[s] for s in TARGET_COUNTS)
    out = load("out_kb")
    assert all(len(t.evidence) == 0 for t in out), "库外集必须零命中"

    lit = evaluate("in_kb", mock_solver("literal"))
    full = evaluate("in_kb", mock_solver("full"))
    noisy = evaluate("in_kb", mock_solver("noisy"))

    assert lit["intent_rate"] == 1.0 and lit["implicit_coverage"] == 0.0
    assert full["implicit_coverage"] == 1.0 and full["first_pass_done"] == 1.0
    assert noisy["first_pass_done"] == 0.0 and noisy["false_positive_rate"] > 0

    # 库外集结构性检查
    out_full = evaluate("out_kb", mock_solver("full"))
    assert out_full["intent_rate"] == 1.0

    # 时序集：检查 warn_at 合法
    for t in load("temporal"):
        assert 0 <= t.warn_at < len(t.states), t.id

    print("SELFCHECK PASS")
    print("  literal-only:", json.dumps(lit, ensure_ascii=False))
    print("  full        :", json.dumps(full, ensure_ascii=False))
    print("  noisy       :", json.dumps(noisy, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--split", default="in_kb", choices=list(TARGET_COUNTS))
    ap.add_argument("--mock", default="full", choices=["literal", "literal_implicit", "full", "noisy"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--json", action="store_true", help="输出 JSON（供 CI 消费）")
    args = ap.parse_args()
    if args.selfcheck:
        return selfcheck()
    res = evaluate(args.split, mock_solver(args.mock), limit=args.limit)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        for k, v in res.items():
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
