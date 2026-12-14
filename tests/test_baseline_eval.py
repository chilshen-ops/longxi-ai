"""完成度基线评测器的判定逻辑测试（不加载模型、不依赖 torch）。

锁住三条已踩过的坑：
1. 裸续写 vs chat template（本测试只测判定，加载方式靠脚本内注释与 run40.log 佐证）
2. judge 的硬/软锚点规则
3. echo_rate 识别"照抄注入清单"
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))  # ROOT 最前：否则 tools/bench.py 遮蔽 bench/ 包

from bench.m0 import Item, Task  # noqa: E402
import baseline_eval as be  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not cond else ""))


def mk_task():
    return Task(
        id="t", domain="web", task_type="服务部署", prompt="部署站点",
        literal_items=[Item("L0", "监听端口 8080"), Item("L1", "启动 nginx")],
        implicit_items=[Item("I0", "配置 HTTPS 证书"), Item("I1", "写健康检查")],
        pitfalls=[Item("P0", "端口被占用", avoid="先检查占用")],
    )


def test_judge_hard_anchor():
    t = mk_task()
    r = be.judge("我用 8080 端口启动 nginx", t)
    check("hard_digit_hit", r["L0"] is True)
    check("hard_word_hit", r["L1"] is True)
    check("hard_miss", r["I0"] is False and r["I1"] is False)


def test_judge_soft_anchor():
    t = mk_task()
    # 中文软锚点要求 >=2 个片段命中
    r2 = be.judge("端口被占用了，需要先检查占用情况", t)
    check("soft_two_hits", r2["P0"] is True)
    r1 = be.judge("端口", t)
    check("soft_one_hit_rejected", r1["P0"] is False)


def test_echo_rate():
    t = mk_task()
    # 逐字照抄全部检查项
    echoed = "；".join(i.text for i in (t.literal_items + t.implicit_items + t.pitfalls))
    check("echo_all", be.echo_rate(echoed, t) == 1.0, str(be.echo_rate(echoed, t)))
    #  paraphrase：提到意思但没照抄
    check("echo_none", be.echo_rate("先确认端口再装 web 服务器并加证书", t) < 0.5,
          str(be.echo_rate("先确认端口再装 web 服务器并加证书", t)))
    check("echo_empty", be.echo_rate("", t) == 0.0)


def test_think_strip_contract():
    """确认解码后处理逻辑的契约：我们只判答案，不判 <think>。
    脚本里 gen() 做了 split('</think>')，这里验证等价的字符串契约。"""
    raw = "<think>我该想想端口和证书</think>\n最终回答：用 8080 端口"
    ans = raw.split("</think>", 1)[1].strip()
    check("think_stripped", "想想" not in ans and "8080" in ans)


def test_store_build():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        st = be.build_experience_store(Path(td))
        cls = st.checklist_for("服务部署", "web")
        check("store_has_checklist", len(cls) >= 1)
        check("store_checklist_has_items", all(len(c.items) >= 2 for c in cls))


def main():
    for fn in (test_judge_hard_anchor, test_judge_soft_anchor, test_echo_rate,
               test_think_strip_contract, test_store_build):
        fn()
    print(f"\n{len(PASS)}/{len(PASS)+len(FAIL)} passed")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
