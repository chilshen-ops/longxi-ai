"""用最新判定逻辑重算已落盘的 baseline 生成结果（不重跑模型）。

生成文本里只存了前 500 字，重算基于这段；echo_rate 同理。
用法：python tools/rescore_baseline.py work/baseline/baseline_in_kb_run40.jsonl
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))  # ROOT 最前：否则 tools/bench.py 遮蔽 bench/ 包

from bench.m0 import Task, load  # noqa: E402
import baseline_eval as be  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: rescore_baseline.py <jsonl>")
        return 2
    p = Path(sys.argv[1])
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    tasks = {t.id: t for split in ("in_kb", "out_kb", "temporal") for t in load(split)}
    modes = [m for m in ("bare", "exp") if m in rows[0]]

    for m in modes:
        metrics = {"intent": [], "implicit": [], "pitfall": [], "echo": []}
        echo_groups = {"low": [], "high": []}
        for r in rows:
            t = tasks.get(r["id"])
            if t is None:
                continue
            text = r[m]["text"]
            done = be.judge(text, t)          # 最新判定
            echo = be.echo_rate(text, t)
            f = lambda items: (sum(done.get(i.id, False) for i in items) / max(1, len(items)))
            metrics["intent"].append(f(t.literal_items))
            metrics["implicit"].append(f(t.implicit_items))
            metrics["pitfall"].append(f(t.pitfalls))
            metrics["echo"].append(echo)
            echo_groups["high" if echo >= 0.15 else "low"].append(f(t.implicit_items))
        out = {k: round(statistics.mean(v), 4) for k, v in metrics.items()}
        out["n"] = len(metrics["intent"])
        print(f"[{m}] {json.dumps(out, ensure_ascii=False)}")
        for g, vals in echo_groups.items():
            if vals:
                print(f"       implicit(echo={g}, n={len(vals)}) = {statistics.mean(vals):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
