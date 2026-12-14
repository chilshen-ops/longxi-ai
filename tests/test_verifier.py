"""外部锚定验证器回归测试。不依赖 pytest/torch。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ksr.experience import ExperienceStore  # noqa: E402
from ksr.verifier import (  # noqa: E402
    Check, VerifyResult, case_from_verification, rule_absent, rule_contains,
    rule_not_empty, rule_regex, tool_command, tool_file_exists, verify,
    verify_accuracy,
)

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not cond else ""))


def test_rules():
    check("contains_hit", rule_contains("hello world", "world").passed)
    check("contains_miss", not rule_contains("hello", "world").passed)
    check("regex_hit", rule_regex("port 8080", r"\d+").passed)
    check("absent_hit", rule_absent("ok", "TODO").passed)
    check("absent_miss", not rule_absent("TODO fix", "TODO").passed)
    check("not_empty", rule_not_empty(" x ").passed and not rule_not_empty("  ").passed)


def test_external_anchor():
    # 只有自评 -> 不通过（自评不算外部锚点）
    self_only = verify([Check("self", "我觉得行", True)])
    check("self_only_rejected", not self_only.ok)

    # 两条不同名的独立规则 -> 通过（共识=≥2 个独立证据，不要求不同 kind）
    two_rules = verify([Check("rule", "r1", True), Check("rule", "r2", True)])
    check("two_independent_rules_accepted", two_rules.ok)

    # 只有一条判据 -> 不通过（无共识）
    one = verify([Check("rule", "only", True)])
    check("single_anchor_rejected", not one.ok and one.reject_reason == "insufficient")

    # 同名判据重复 -> 只算一条独立证据，不通过
    dup = verify([Check("rule", "same", True), Check("rule", "same", True)])
    check("duplicate_name_not_independent", not dup.ok)

    # 混合外部判据且全过 -> 通过
    two = verify([Check("rule", "r1", True), Check("tool", "t1", True)])
    check("two_kinds_accepted", two.ok)
    check("anchors_exclude_self", all(a["kind"] != "self" for a in two.anchors()))

    # 有一类失败 -> 不通过（require_all）
    mixed = verify([Check("rule", "r1", True), Check("tool", "t1", False)])
    check("any_fail_rejected", not mixed.ok)


def test_tool_command_with_runner():
    ok = tool_command(["echo", "hi"], expect_rc=0, expect_stdout="hi",
                      runner=lambda cmd: (0, "hi\n"))
    check("tool_runner_pass", ok.passed and ok.kind == "tool")

    bad = tool_command(["false"], expect_rc=0, runner=lambda cmd: (1, ""))
    check("tool_runner_rc_fail", not bad.passed)

    hit = tool_command(["x"], expect_rc=0, expect_stdout="OK", runner=lambda cmd: (0, "OK"))
    check("tool_stdout_match", hit.passed)

    miss = tool_command(["x"], expect_rc=0, expect_stdout="NO", runner=lambda cmd: (0, "OK"))
    check("tool_stdout_mismatch", not miss.passed)

    def boom(cmd):
        raise RuntimeError("timeout")
    err = tool_command(["x"], runner=boom)
    check("tool_exception_safe", not err.passed and "RuntimeError" in err.detail)


def test_tool_file():
    hit = tool_file_exists("/any", fs_ok=lambda p: True)
    miss = tool_file_exists("/any", fs_ok=lambda p: False)
    check("file_exists_pass", hit.passed)
    check("file_exists_fail", not miss.passed)


def test_case_integration():
    """验证结果 -> 案例 -> 经验体门槛，应当一路通过。"""
    result = verify([Check("rule", "包含健康检查", True),
                     Check("tool", "curl /health", True)])
    case = case_from_verification("c1", "服务部署", "加健康检查",
                                  "新增 /health 接口", "监控需要探活", result, "success")
    v = ExperienceStore.check_case(case)
    check("case_with_anchors_accepted", v.accept, str(v.reasons))

    # 自评生成的案例应被经验体拒绝
    fake = VerifyResult(ok=True, checks=[Check("self", "我觉得行", True)])
    case2 = case_from_verification("c2", "服务部署", "x", "y", "z", fake, "success")
    v2 = ExperienceStore.check_case(case2)
    check("case_self_anchor_rejected", not v2.accept)


def test_verify_accuracy():
    def v(text):
        return verify([Check("rule", "有答案", "答案" in text),
                       Check("tool", "已执行", "执行" in text)])
    cases = [("答案 执行", True), ("答案", False), ("执行", False), ("答案 执行 多了", True)]
    m = verify_accuracy(cases, v)
    check("verify_acc_perfect", m["accuracy"] == 1.0 and m["false_pass"] == 0, str(m))

    # 判据不足的验证器要被标记为 insufficient（不算成功拦截，避免准确率虚高）
    def lax(text):
        return verify([Check("rule", "非空", bool(text))])
    m2 = verify_accuracy([("垃圾", False), ("答案 执行", True)], lax)
    check("verify_acc_catches_insufficient", m2["insufficient"] == 2 and m2["judged"] == 0, str(m2))

    # 判据够但会误放行坏交付的验证器，必须被 false_pass 抓出来
    def wrong(text):
        return verify([Check("rule", "r", True), Check("tool", "t", True)])
    m3 = verify_accuracy([("垃圾", False), ("答案 执行", True)], wrong)
    check("verify_acc_catches_false_pass", m3["false_pass"] == 1 and m3["accuracy"] == 0.5, str(m3))


def main():
    for fn in (test_rules, test_external_anchor, test_tool_command_with_runner,
               test_tool_file, test_case_integration, test_verify_accuracy):
        fn()
    print(f"\n{len(PASS)}/{len(PASS)+len(FAIL)} passed")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
