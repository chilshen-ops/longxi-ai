"""外部锚定验证器（ DESIGN.md 3.4 节）。

铁律：验证优先用确定性判据（rule/tool），自评只做粗筛、不做终判。
这是针对现有 SequenceCorrector 准确率仅 0.59 的补救——那个是模型自评，
这里用外部证据（规则、命令执行结果、文件状态）来判定交付是否到位。

验证器本身可被评测：给一组已知对错的交付物，测它的准确率（见 verify_accuracy）。
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .experience import CaseRecord


@dataclass
class Check:
    kind: str            # rule | tool | human | self
    name: str
    passed: bool
    detail: str = ""


@dataclass
class VerifyResult:
    ok: bool
    checks: List[Check] = field(default_factory=list)
    need_human: bool = False
    # 拒绝原因：insufficient=判据不足（没资格判），failed=外部判据真的失败了。
    # 区分二者很重要：把"没判据而拒绝"算成"发现错误"会让验证器准确率虚高。
    reject_reason: str = ""

    def anchors(self) -> List[Dict]:
        """转成经验体写入门槛要的 anchors 格式（只含外部判据）。"""
        return [{"kind": c.kind, "value": c.name, "pass": c.passed}
                for c in self.checks if c.kind in ("rule", "tool", "human")]


# ── 确定性规则检查 ───────────────────────────────────────────────────────────
def rule_contains(text: str, needle: str) -> Check:
    return Check("rule", f"包含:{needle}", needle in text)


def rule_regex(text: str, pattern: str) -> Check:
    return Check("rule", f"正则:{pattern}", bool(re.search(pattern, text)))


def rule_absent(text: str, needle: str) -> Check:
    return Check("rule", f"不含:{needle}", needle not in text)


def rule_not_empty(text: str) -> Check:
    return Check("rule", "非空", bool(text and text.strip()))


# ── 工具执行检查（外部锚定的核心）─────────────────────────────────────────────
def tool_command(cmd: List[str], *, expect_rc: int = 0,
                 expect_stdout: Optional[str] = None, timeout: int = 10,
                 runner: Optional[Callable[[List[str]], tuple]] = None) -> Check:
    """执行真实命令，用退出码/输出判定。runner 可注入以便测试不真的跑命令。"""
    try:
        if runner is not None:
            rc, out = runner(cmd)
        else:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            rc, out = r.returncode, r.stdout
        ok = (rc == expect_rc)
        if expect_stdout is not None:
            ok = ok and (expect_stdout in out)
        return Check("tool", "命令:" + " ".join(cmd)[:60], ok, f"rc={rc}")
    except Exception as ex:  # noqa: BLE001
        return Check("tool", "命令:" + " ".join(cmd)[:60], False, f"{type(ex).__name__}: {ex}")


def tool_file_exists(path: str, fs_ok: Optional[Callable[[str], bool]] = None) -> Check:
    import os
    ok = fs_ok(path) if fs_ok else os.path.exists(path)
    return Check("tool", f"文件存在:{path}", ok)


# ── 共识判定 ─────────────────────────────────────────────────────────────────
def verify(checks: List[Check], *, min_independent: int = 2,
           require_all_pass: bool = True) -> VerifyResult:
    """汇总判定：外部判据（rule/tool/human）里至少有 min_independent 条**独立**判据，
    且（默认）全部通过。

    独立 = 判据名去重。此前按 kind 计数要求"至少 2 类"，但问答/任务的证据天然都是
    rule 类，导致永远判 insufficient（实测踩过）。共识验证的本质是"至少两个独立证据"，
    不是"必须是两类不同的验证手段"——同类的两条不同规则也是独立证据。
    """
    ext = [c for c in checks if c.kind in ("rule", "tool", "human")]
    independent = {c.name for c in ext}
    passed = all(c.passed for c in ext) if require_all_pass else any(c.passed for c in ext)
    insufficient = len(independent) < min_independent or not ext
    ok = (not insufficient) and passed
    reason = "" if ok else ("insufficient" if insufficient else "failed")
    return VerifyResult(ok=ok, checks=checks, need_human=any(c.kind == "human" for c in checks),
                        reject_reason=reason)


def case_from_verification(case_id: str, task_type: str, title: str, content: str,
                           why: str, result: VerifyResult, outcome: str,
                           signals: Optional[List[str]] = None) -> CaseRecord:
    """把验证结果封装成可入库案例（带外部锚点，过写入门槛）。"""
    return CaseRecord(
        id=case_id, task_type=task_type, title=title, description=title,
        content=content, outcome=outcome, why=why,
        signals=list(signals or []), verification={"anchors": result.anchors()},
    )


def verify_accuracy(cases: List[tuple], verifier: Callable[[str], VerifyResult]) -> Dict:
    """评测验证器本身：cases = [(交付物文本, 是否应通过), ...]。"""
    n = len(cases)
    if not n:
        return {"n": 0, "accuracy": 0.0}
    tp = tn = fp = fn = insufficient = 0
    for text, should_pass in cases:
        r = verifier(text)
        got = r.ok
        if r.reject_reason == "insufficient":
            insufficient += 1          # 没资格判，不算成功拦截也不算漏判
            continue
        if got and should_pass:
            tp += 1
        elif not got and not should_pass:
            tn += 1
        elif got and not should_pass:
            fp += 1
        else:
            fn += 1
    judged = tp + tn + fp + fn
    return {
        "n": n, "judged": judged, "insufficient": insufficient,
        "accuracy": round((tp + tn) / max(1, judged), 4),
        "precision": round(tp / max(1, tp + fp), 4),
        "recall": round(tp / max(1, tp + fn), 4),
        "false_pass": fp,
    }
