"""经验体回归测试：写入门槛 + 分层检索 + 持久化。

不依赖 pytest/torch：python tests/test_experience.py
每条测试对应 DESIGN.md 的一条设计约束。
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ksr.experience import (  # noqa: E402
    CaseRecord, CheckItem, Checklist, ExperienceStore, Pitfall, Verdict,
)

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not cond else ""))


def good_checklist():
    return Checklist(
        id="cl-web", task_type="服务部署", domain="web",
        items=[CheckItem("L1", "启动 web 服务", "tool"),
               CheckItem("L2", "监听端口 8080", "rule")],
        pitfalls=[Pitfall("P1", "端口被占用", "启动失败", "先检查端口占用")],
        tests_passed=True, pass_rate=0.9,
    )


def good_case(outcome="success", anchors=None):
    if anchors is None:
        anchors = [{"kind": "tool", "value": "执行成功", "pass": True},
                   {"kind": "rule", "value": "符合约束", "pass": True}]
    return CaseRecord(
        id=f"case-{outcome}", task_type="服务部署", title="端口占用排查",
        description="服务起不来时先查端口", content="netstat 查占用 -> 换端口或杀进程",
        outcome=outcome, why="端口冲突是最常见原因，先排除",
        signals=["启动失败日志", "端口被占用提示"], domain="web",
        verification={"anchors": anchors},
    )


def test_checklist_gate():
    cl = good_checklist()
    check("checklist_good_accepted", ExperienceStore.check_checklist(cl).accept)

    bad = good_checklist()
    bad.tests_passed = False
    v = ExperienceStore.check_checklist(bad)
    check("checklist_no_tests_rejected", not v.accept and "tests_passed" in v.reasons)

    bad2 = good_checklist()
    bad2.items = []
    check("checklist_empty_rejected", not ExperienceStore.check_checklist(bad2).accept)

    bad3 = good_checklist()
    bad3.items[0].verify_how = "自评"
    check("checklist_bad_verify_rejected", not ExperienceStore.check_checklist(bad3).accept)

    bad4 = good_checklist()
    bad4.pitfalls[0].avoidance = ""
    check("checklist_pitfall_no_avoid_rejected", not ExperienceStore.check_checklist(bad4).accept)


def test_case_gate():
    check("case_good_accepted", ExperienceStore.check_case(good_case()).accept)

    # 自评不算外部锚定
    selfonly = good_case(anchors=[{"kind": "self", "value": "我觉得对", "pass": True}])
    v = ExperienceStore.check_case(selfonly)
    check("case_self_eval_rejected", not v.accept and "external_anchor" in v.reasons)

    # 只有一个判据通过 -> 无共识
    one = good_case(anchors=[{"kind": "tool", "value": "ok", "pass": True},
                             {"kind": "rule", "value": "no", "pass": False}])
    v = ExperienceStore.check_case(one)
    check("case_single_anchor_rejected", not v.accept and "consensus_2" in v.reasons)

    # 失败案例也应可入库（ReasoningBank：失败教训价值高）
    fail = good_case(outcome="failure")
    check("case_failure_accepted", ExperienceStore.check_case(fail).accept)

    # 没有 why -> 流水账，拒绝
    nowhy = good_case()
    nowhy.why = ""
    v = ExperienceStore.check_case(nowhy)
    check("case_no_why_rejected", not v.accept and "has_why" in v.reasons)

    bad_outcome = good_case()
    bad_outcome.outcome = "maybe"
    check("case_bad_outcome_rejected", not ExperienceStore.check_case(bad_outcome).accept)


def test_store_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        s = ExperienceStore(td)
        check("cl_reject_bad_persist", not s.add_checklist(_mk_bad_cl()).accept)
        check("cl_accept_good", s.add_checklist(good_checklist()).accept)
        check("case_accept_good", s.add_case(good_case()).accept)
        check("case_reject_self", not s.add_case(good_case(anchors=[{"kind": "self", "pass": True}])).accept)

        # 重新加载
        s2 = ExperienceStore(td)
        check("cl_persisted", "cl-web" in s2.checklists)
        check("case_persisted", "case-success" in s2.cases)
        check("case_emb_persisted", "case-success" in s2._emb)
        st = s2.stats()
        check("stats_counts", st["checklists"] == 1 and st["cases"] == 1, str(st))


def _mk_bad_cl():
    c = good_checklist()
    c.tests_passed = False
    return c


def test_retrieval():
    with tempfile.TemporaryDirectory() as td:
        s = ExperienceStore(td)
        s.add_checklist(good_checklist())
        s.add_case(good_case())
        fail = good_case("failure")
        fail.id = "case-fail"
        fail.title = "权限不足排查"
        fail.content = "检查用户权限和 sudo 配置"
        fail.signals = ["permission denied"]
        s.add_case(fail)

        cls = s.checklist_for("服务部署", "web")
        check("checklist_active_inject", len(cls) == 1 and cls[0].id == "cl-web")

        hits = s.search_cases("端口占用 启动失败", top_k=2)
        check("case_search_returns", len(hits) == 2, str(len(hits)))
        check("case_search_ordered", hits[0][0] >= hits[1][0])

        sigs = s.signals_for("端口占用")
        check("signals_aggregated", any("端口" in x for x in sigs), str(sigs))

        check("domain_filter", all(c.domain in ("web", "general") for _, c in
                                   s.search_cases("x", domain="web")))


def test_force_override():
    """force 只能由调用方显式使用，用于人工修订；默认门槛仍生效。"""
    with tempfile.TemporaryDirectory() as td:
        s = ExperienceStore(td)
        bad = good_case(anchors=[{"kind": "self", "pass": True}])
        v = s.add_case(bad, force=True)
        check("force_accepted", v.accept is False and bad.id in s.cases)


def main():
    for fn in (test_checklist_gate, test_case_gate, test_store_roundtrip,
               test_retrieval, test_force_override):
        fn()
    print(f"\n{len(PASS)}/{len(PASS)+len(FAIL)} passed")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
