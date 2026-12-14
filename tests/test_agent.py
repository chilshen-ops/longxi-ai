"""Agent 逻辑测试：检索 + 覆盖判定 + 检查表召回（不加载模型、不依赖 torch）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))  # ROOT 最前，避免 tools/bench.py 遮蔽 bench/

from ksr.experience import ExperienceStore  # noqa: E402
import agent as ag  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not cond else ""))


def test_retrieve():
    facts = ag.seed_facts()
    hits = ag.Agent.retrieve("8000 端口跑的是什么服务", facts)
    check("retrieve_hit_port", bool(hits) and hits[0][1] == "8000 端口跑的是什么服务", str(hits[:1]))
    check("retrieve_answer", bool(hits) and hits[0][2] == "svc00")

    h2 = ag.Agent.retrieve("HTTPS 默认端口", facts)
    check("retrieve_https", bool(h2) and h2[0][2] == "443", str(h2[:1]))

    h3 = ag.Agent.retrieve("完全不相关的问题 xyz", facts)
    check("retrieve_miss", len(h3) == 0, str(h3))

    # 数字检索优先：多个事实都含"端口"，但问 3306 应优先 MySQL
    h4 = ag.Agent.retrieve("3306 是哪个端口", facts)
    check("retrieve_digit_weight", bool(h4) and h4[0][2] == "3306", str(h4[:1]))


def test_cover_check():
    # 硬锚点：数字命中
    c = ag.Agent._cover_check("监听 8001 端口", "监听端口 8001")
    check("cover_digit", c.passed)
    c2 = ag.Agent._cover_check("监听 9000 端口", "监听端口 8001")
    check("cover_digit_miss", not c2.passed)
    # 中文软锚点
    c3 = ag.Agent._cover_check("要配置反向代理和域名", "配置反向代理")
    check("cover_soft", c3.passed)
    c4 = ag.Agent._cover_check("随便写点什么", "配置反向代理")
    check("cover_soft_miss", not c4.passed)


def test_checklist_recall():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        st = ExperienceStore(td)
        st.add_checklist(ag.default_checklist(), force=True)
        got = st.checklist_for("服务部署", "web")
        check("checklist_recall", len(got) == 1 and got[0].id == "cl-ops-web")
        check("checklist_items", len(got[0].items) == 4)
        # 不匹配的任务类型不返回
        check("checklist_no_false_hit", len(st.checklist_for("数据库配置", "db")) == 0)


def test_verify_contract():
    """ask/task 的 ok 判据依赖 verify：两类判据 + 全过。这里验证契约。"""
    from ksr.verifier import Check, verify
    r = verify([Check("rule", "非空", True), Check("rule", "含答案", True)])
    check("verify_two_rules_ok", r.ok)
    r2 = verify([Check("rule", "非空", True)])
    check("verify_one_rule_insufficient", not r2.ok and r2.reject_reason == "insufficient")


def main():
    for fn in (test_retrieve, test_cover_check, test_checklist_recall, test_verify_contract):
        fn()
    print(f"\n{len(PASS)}/{len(PASS)+len(FAIL)} passed")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
