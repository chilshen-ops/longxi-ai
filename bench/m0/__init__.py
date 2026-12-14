"""M0 基准集：库内 500 / 库外 200 / 时序 100 + 完成度判据。

数据格式（每个 task 一个 JSON 对象）：

  id, domain, task_type, prompt
  literal_items:  [{id, text}]       字面要求，必须做到
  implicit_items: [{id, text, why}]  用户没说但需要，做到才算周全
  pitfalls:       [{id, text, avoid}] 常见坑，提前避开才算完善
  evidence:       检索应命中的知识条目 id 列表（库外集为空 = 零命中）
  source:         synthetic | curated

判据（tools/completion_eval.py 计算）：
  意图命中率 / 隐含覆盖率 / 遗漏捕获率 / 一次交付达标率 / pass^k / 误报率
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parent / "data"

SPLITS = ("in_kb", "out_kb", "temporal")
TARGET_COUNTS = {"in_kb": 500, "out_kb": 200, "temporal": 100}


@dataclass
class Item:
    id: str
    text: str
    why: str = ""
    avoid: str = ""


@dataclass
class Task:
    id: str
    domain: str
    task_type: str
    prompt: str
    literal_items: List[Item] = field(default_factory=list)
    implicit_items: List[Item] = field(default_factory=list)
    pitfalls: List[Item] = field(default_factory=list)
    evidence: List[str] = field(default_factory=list)
    source: str = "synthetic"
    # 时序集专用：问题发生前的状态序列与预警时点
    states: List[str] = field(default_factory=list)
    outcome: str = ""
    warn_at: int = -1

    def to_dict(self) -> Dict:
        d = {
            "id": self.id, "domain": self.domain, "task_type": self.task_type,
            "prompt": self.prompt,
            "literal_items": [vars(i) for i in self.literal_items],
            "implicit_items": [vars(i) for i in self.implicit_items],
            "pitfalls": [vars(i) for i in self.pitfalls],
            "evidence": self.evidence, "source": self.source,
        }
        if self.states:
            d.update({"states": self.states, "outcome": self.outcome, "warn_at": self.warn_at})
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> "Task":
        mk = lambda xs: [Item(**x) for x in xs]
        t = cls(
            id=d["id"], domain=d["domain"], task_type=d["task_type"], prompt=d["prompt"],
            literal_items=mk(d.get("literal_items", [])),
            implicit_items=mk(d.get("implicit_items", [])),
            pitfalls=mk(d.get("pitfalls", [])),
            evidence=list(d.get("evidence", [])), source=d.get("source", "synthetic"),
        )
        if "states" in d:
            t.states, t.outcome, t.warn_at = list(d["states"]), d.get("outcome", ""), d.get("warn_at", -1)
        return t


def split_path(split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split}")
    return DATA_DIR / f"{split}.json"


def load(split: str) -> List[Task]:
    p = split_path(split)
    if not p.exists():
        raise FileNotFoundError(f"M0 split '{split}' not generated; run python -m bench.m0.generate")
    return [Task.from_dict(d) for d in json.loads(p.read_text(encoding="utf-8"))]
