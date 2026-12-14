"""经验体：检查表层（L2）+ 案例层（L3）+ 写入门槛。

设计依据（docs/DESIGN.md 第 2、3 节）：
  - 检查表 = "这类任务做到位必须检查什么"，含坑点库；必须过 tests 才入库。
  - 案例存"为什么"（title/description/content + outcome + why），成功失败都存。
  - 写入门槛：外部锚定验证 + 共识验证（>=2 独立判据），防自我确认陷阱（EDV/CoEvoSkills）。
  - 分层注入：检查表主动注入，案例反应式检索（AMD 结论）。

本模块**不依赖 torch**，纯标准库：便于在任何环境测试；embedding 由调用方注入
（一个 callable(text)->list[float]），没有就用轻量哈希向量兜底。
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _hash_embed(text: str, dim: int = 64) -> List[float]:
    """无模型时的确定性兜底向量：词频哈希（仅用于结构测试，不代表语义质量）。"""
    vec = [0.0] * dim
    for tok in text.split():
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


@dataclass
class CheckItem:
    id: str
    text: str
    verify_how: str = "rule"          # rule | tool | human
    required: bool = True


@dataclass
class Pitfall:
    id: str
    text: str
    symptom: str = ""
    avoidance: str = ""


@dataclass
class Checklist:
    id: str
    task_type: str
    domain: str
    items: List[CheckItem] = field(default_factory=list)
    pitfalls: List[Pitfall] = field(default_factory=list)
    tests_passed: bool = False        # 写入门槛：必须过 tests
    version: int = 1
    pass_rate: float = 0.0
    created_at: str = field(default_factory=_now)
    meta: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "Checklist":
        return cls(
            id=d["id"], task_type=d["task_type"], domain=d["domain"],
            items=[CheckItem(**x) for x in d.get("items", [])],
            pitfalls=[Pitfall(**x) for x in d.get("pitfalls", [])],
            tests_passed=bool(d.get("tests_passed", False)),
            version=int(d.get("version", 1)), pass_rate=float(d.get("pass_rate", 0.0)),
            created_at=d.get("created_at", _now()), meta=dict(d.get("meta", {})),
        )


@dataclass
class CaseRecord:
    """案例层：存"为什么"，成功失败都存（ReasoningBank 结论）。"""
    id: str
    task_type: str
    title: str
    description: str
    content: str                      # 可迁移的解题策略
    outcome: str                      # success | failure
    why: str                          # 为什么成功/失败（关键字段）
    signals: List[str] = field(default_factory=list)   # 前兆特征，供预见模块
    domain: str = "general"
    verification: Dict = field(default_factory=dict)   # 写入门槛的证据
    usage_count: int = 0
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "CaseRecord":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class Verdict:
    """写入门槛的判定结果。"""
    accept: bool
    reasons: List[str] = field(default_factory=list)
    checks: Dict[str, bool] = field(default_factory=dict)


class ExperienceStore:
    """检查表 + 案例的持久化与检索。仅标准库，embedding 可注入。"""

    def __init__(self, root: str | Path, embed_fn: Optional[Callable[[str], List[float]]] = None,
                 dim: int = 64):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.embed_fn = embed_fn or _hash_embed
        self.dim = dim
        self._cl_path = self.root / "checklists.jsonl"
        self._case_path = self.root / "cases.jsonl"
        self._emb_path = self.root / "case_emb.json"
        self.checklists: Dict[str, Checklist] = {}
        self.cases: Dict[str, CaseRecord] = {}
        self._emb: Dict[str, List[float]] = {}
        self._load()

    # ── 持久化 ────────────────────────────────────────────────────────────────
    def _load(self) -> None:
        if self._cl_path.exists():
            for line in self._cl_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    c = Checklist.from_dict(json.loads(line))
                    self.checklists[c.id] = c
        if self._case_path.exists():
            for line in self._case_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    c = CaseRecord.from_dict(json.loads(line))
                    self.cases[c.id] = c
        if self._emb_path.exists():
            self._emb = json.loads(self._emb_path.read_text(encoding="utf-8"))

    def _save_checklists(self) -> None:
        self._cl_path.write_text(
            "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in self.checklists.values()),
            encoding="utf-8")

    def _save_cases(self) -> None:
        self._case_path.write_text(
            "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in self.cases.values()),
            encoding="utf-8")
        self._emb_path.write_text(json.dumps(self._emb, ensure_ascii=False), encoding="utf-8")

    # ── 写入门槛（核心）────────────────────────────────────────────────────────
    @staticmethod
    def check_checklist(cl: Checklist) -> Verdict:
        """检查表入库门槛：必须通过 tests + 有实际检查项 + 坑点有规避方法。"""
        checks = {
            "tests_passed": cl.tests_passed,
            "has_items": len(cl.items) > 0,
            "items_have_verify": all(i.verify_how in ("rule", "tool", "human") for i in cl.items),
            "pitfalls_have_avoidance": all(bool(p.avoidance) for p in cl.pitfalls),
        }
        bad = [k for k, v in checks.items() if not v]
        return Verdict(accept=not bad, reasons=bad, checks=checks)

    @staticmethod
    def check_case(case: CaseRecord) -> Verdict:
        """案例入库门槛（防自我确认）：
        1. 外部锚定：verification 必须来自非自评的判据（rule/tool/human）。
        2. 共识验证：>=2 个独立判据同意（判据字符串去重后计数）。
        3. 存了 why：不能只有流水账。
        """
        anchors = case.verification.get("anchors", [])   # [{kind, value, pass}]
        kinds = {a.get("kind") for a in anchors if a.get("kind") in ("rule", "tool", "human")}
        passes = [a for a in anchors if a.get("kind") in ("rule", "tool", "human") and a.get("pass")]
        distinct_pass = {a.get("kind") for a in passes}
        checks = {
            "external_anchor": len(kinds) >= 1,
            "consensus_2": len(distinct_pass) >= 2,
            "has_why": bool(case.why.strip()),
            "outcome_valid": case.outcome in ("success", "failure"),
            "content_nonempty": bool(case.content.strip()),
        }
        bad = [k for k, v in checks.items() if not v]
        return Verdict(accept=not bad, reasons=bad, checks=checks)

    def add_checklist(self, cl: Checklist, *, force: bool = False) -> Verdict:
        v = self.check_checklist(cl)
        if v.accept or force:
            self.checklists[cl.id] = cl
            self._save_checklists()
        return v

    def add_case(self, case: CaseRecord, *, force: bool = False) -> Verdict:
        v = self.check_case(case)
        if v.accept or force:
            self.cases[case.id] = case
            self._emb[case.id] = self.embed_fn(
                f"{case.title} {case.description} {case.content} {case.why}")
            self._save_cases()
        return v

    # ── 检索 ──────────────────────────────────────────────────────────────────
    def checklist_for(self, task_type: str, domain: str = "") -> List[Checklist]:
        """主动注入：按任务类型精确匹配，domain 作为次级过滤。"""
        out = [c for c in self.checklists.values() if c.task_type == task_type]
        if domain:
            out = [c for c in out if c.domain in (domain, "general")]
        return sorted(out, key=lambda c: (-c.pass_rate, -c.version))

    def search_cases(self, query: str, top_k: int = 3,
                     domain: str = "") -> List[Tuple[float, CaseRecord]]:
        """反应式检索：余弦相似（AMD 结论：案例按需取，检查表主动给）。"""
        qv = self.embed_fn(query)
        scored: List[Tuple[float, CaseRecord]] = []
        for cid, ev in self._emb.items():
            case = self.cases[cid]
            if domain and case.domain not in (domain, "general"):
                continue
            s = sum(a * b for a, b in zip(qv, ev))
            scored.append((s, case))
        scored.sort(key=lambda x: -x[0])
        return scored[:top_k]

    def signals_for(self, query: str, top_k: int = 5) -> List[str]:
        """供预见模块：取相似案例的前兆特征。"""
        sigs: List[str] = []
        for _, case in self.search_cases(query, top_k=top_k):
            sigs.extend(case.signals)
        return list(dict.fromkeys(sigs))  # 去重保序

    def stats(self) -> Dict:
        return {
            "checklists": len(self.checklists),
            "checklists_passed": sum(1 for c in self.checklists.values() if c.tests_passed),
            "cases": len(self.cases),
            "cases_success": sum(1 for c in self.cases.values() if c.outcome == "success"),
            "cases_failure": sum(1 for c in self.cases.values() if c.outcome == "failure"),
        }
