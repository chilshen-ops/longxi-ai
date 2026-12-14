"""可用的最小 Agent：能问答、能接任务、能自检。

把已实现的各层串成一条真实链路（对应 DESIGN.md 3.1 管线）：
  问/任务 → [事实检索 + 检查表主动注入] → 底座生成 → [外部锚定验证] → 交付

两种模式：
  ask  简单问答：检索知识库 → 【已知】注入 → 回答（含出处）
  task 交办任务：召回检查表/坑点 → 生成方案 → 外部验证覆盖度

用法（GPU venv、清 PYTHONPATH）：
  unset PYTHONPATH
  KSR_CHAT_MODEL=A:/default-workspace/qwen3-1.7b \
  .venv-gpu/Scripts/python.exe tools/agent.py --selftest

与 chatui.py 的分工：chatui 是带工具调用的聊天台；agent 是"任务完成度"的最小可测载体，
所有交付都走 verifier 的外部锚定，不靠模型自评。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))  # ROOT 最前：否则 tools/bench.py 遮蔽 bench/ 包

from ksr.experience import CheckItem, Checklist, ExperienceStore, Pitfall  # noqa: E402
from ksr.verifier import Check, rule_contains, rule_not_empty, verify  # noqa: E402

MODEL_PATH = os.environ.get("KSR_CHAT_MODEL", r"A:\default-workspace\qwen3-0.6b")
EXP_DIR = ROOT / "work" / "agent_exp"


def seed_facts() -> List[Tuple[str, str, str]]:
    """(domain, 问题, 答案)。默认一组运维事实，便于自检问答准确率。"""
    return [
        ("ops", "8000 端口跑的是什么服务", "svc00"),
        ("ops", "8001 端口跑的是什么服务", "svc01"),
        ("ops", "9000 端口跑的是什么服务", "svc10"),
        ("ops", "9100 端口跑的是什么服务", "svc20"),
        ("ops", "nginx 默认监听哪个端口", "80"),
        ("ops", "HTTPS 默认端口是多少", "443"),
        ("ops", "MySQL 默认端口是多少", "3306"),
        ("ops", "Redis 默认端口是多少", "6379"),
        ("ops", "查看端口占用的命令", "netstat -ano"),
        ("ops", "Linux 查看磁盘剩余空间", "df -h"),
    ]


def fact_text(q: str, a: str) -> str:
    return f"{q}：{a}"


class Agent:
    def __init__(self, model_path: str = MODEL_PATH, exp_dir: Path = EXP_DIR):
        self.model_path = model_path
        self.exp = ExperienceStore(exp_dir)
        self._loaded = False
        self.facts = seed_facts()

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path, dtype=torch.float16, device_map="cuda:0", low_cpu_mem_usage=True)
        self.model.eval()
        self._loaded = True

    @staticmethod
    def retrieve(question: str, facts: List[Tuple[str, str, str]], top_k: int = 3):
        """符号检索：数字/英文专名权重更高。不依赖嵌入，快且可单测。"""
        toks = set(re.findall(r"\d+|[A-Za-z_]+|[\u4e00-\u9fff]{2,4}", question.lower()))
        scored = []
        for dom, q, a in facts:
            # 问题与答案都参与匹配：用户可能拿答案值反查（"3306 是哪个端口"，
            # 事实的问题里没有 3306，答案里有）。
            hay = (q + " " + a).lower()
            s = sum(1 for t in toks if t in hay)
            s += sum(2 for t in toks if re.fullmatch(r"\d+|[a-z_]+", t) and t in hay)
            if s > 0:
                scored.append((s, (dom, q, a)))
        scored.sort(key=lambda x: -x[0])
        return [x[1] for x in scored[:top_k]]

    def _gen(self, prompt: str, max_new: int, think: bool = False) -> str:
        """think=False 时用 Qwen3 的 enable_thinking=False，直接给结论。

        实测：默认思考模式下 max_new=120 会在 </think> 之前被截断，输出只剩半截思考。
        简单的问答/清单覆盖任务不需要长思考，关掉更稳、更快、更干净。
        """
        msgs = [{"role": "user", "content": prompt}]
        try:
            text = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=think)
        except TypeError:  # 老版本 tokenizer 不认这个参数
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt").to("cuda")
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id,
                                      eos_token_id=self.tok.eos_token_id)
        res = self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        if "</think>" in res:
            res = res.split("</think>", 1)[1]
        elif " thinking" in res:
            res = res.split(" thinking", 1)[1]
        return res.strip()

    # ── 模式一：简单问答 ─────────────────────────────────────────────────────
    def ask(self, question: str, max_new: int = 120) -> Dict:
        hits = self.retrieve(question, self.facts)
        ctx = "\n".join(f"【已知】{fact_text(q, a)}" for _, q, a in hits)
        prompt = ("根据下面给出的事实回答问题；事实里有答案就直接给出答案，不要编造。\n"
                  + (ctx + "\n" if ctx else "")
                  + f"问题：{question}\n回答：")
        answer = self._gen(prompt, max_new)
        checks: List[Check] = [rule_not_empty(answer)]
        if hits:
            checks.append(rule_contains(answer, hits[0][2]))
        result = verify(checks, min_independent=2)
        return {
            "mode": "ask", "question": question, "answer": answer,
            "sources": [{"q": q, "a": a} for _, q, a in hits],
            "ok": result.ok, "note": "ok=非空 且 答案含检索到的正确值",
        }

    # ── 模式二：交办任务（检查表驱动 + 外部验证）──────────────────────────────
    def task(self, task_text: str, task_type: str, domain: str, max_new: int = 320) -> Dict:
        cls = self.exp.checklist_for(task_type, domain)
        cl = cls[0] if cls else None
        if cl:
            must = "\n".join(f"- {i.text}" for i in cl.items)
            pits = "\n".join(f"- {p.text}" + (f"（{p.avoidance}）" if p.avoidance else "")
                             for p in cl.pitfalls)
            prompt = ("你是运维助手。请给出完整可执行的方案，逐条覆盖下面的要点"
                      + ("，并避开常见坑。\n" if pits else "。\n")
                      + f"[必须覆盖]\n{must}\n" + (f"[常见坑]\n{pits}\n" if pits else "")
                      + f"\n任务：{task_text}\n方案：")
        else:
            prompt = f"你是运维助手。请给出完整可执行的方案。\n任务：{task_text}\n方案："
        answer = self._gen(prompt, max_new)

        checks: List[Check] = [rule_not_empty(answer)]
        covered = []
        if cl:
            for it in cl.items:
                c = self._cover_check(answer, it.text)
                checks.append(c)
                covered.append({"item": it.text, "covered": c.passed})
        result = verify(checks, min_independent=2, require_all_pass=False)
        cov = (sum(1 for x in covered if x["covered"]) / len(covered)) if covered else 0.0
        return {
            "mode": "task", "task": task_text, "answer": answer,
            "checklist": cl.id if cl else None,
            "covered": covered, "coverage": round(cov, 3),
            "ok": cov >= 0.8 and result.ok,
            "note": "ok=覆盖≥80% 且非空",
        }

    @staticmethod
    def _cover_check(answer: str, item_text: str) -> Check:
        resp = answer.lower()
        hard = re.findall(r"\d+|/[a-z_]+|[a-z_]{3,}", item_text.lower())
        if hard:
            return Check("rule", f"覆盖:{item_text}", any(h in resp for h in hard))
        han = re.findall(r"[\u4e00-\u9fff]+", item_text.lower())
        segs: List[str] = []
        for s in han:
            segs += [s[i:i + 2] for i in range(max(1, len(s) - 1))]
        hits = sum(1 for w in dict.fromkeys(segs) if w in resp)
        return Check("rule", f"覆盖:{item_text}", hits >= 2)


def default_checklist() -> Checklist:
    return Checklist(
        id="cl-ops-web", task_type="服务部署", domain="web",
        items=[CheckItem("L0", "监听端口 8001", "rule"),
               CheckItem("L1", "配置反向代理", "rule"),
               CheckItem("L2", "配置 HTTPS 证书", "rule"),
               CheckItem("L3", "写健康检查", "rule")],
        pitfalls=[Pitfall("P0", "端口被占用", "启动失败", "先检查端口占用")],
        tests_passed=True, pass_rate=0.9,
    )


def selftest(agent: Agent) -> int:
    agent.load()
    print(f"loaded {agent.model_path}", flush=True)

    facts = agent.facts
    correct = 0
    for _, q, a in facts:
        r = agent.ask(q)
        ok = a.lower() in r["answer"].lower()
        correct += int(ok)
        print(f"  ASK {'✓' if ok else '✗'} {q} -> {r['answer'][:60]!r}", flush=True)
    ask_acc = correct / len(facts)
    print(f"\n问答准确率: {correct}/{len(facts)} = {ask_acc:.3f}", flush=True)

    agent.exp.add_checklist(default_checklist(), force=True)
    t = agent.task("给站点 8001 加健康检查并对外提供访问", "服务部署", "web")
    print(f"\n任务覆盖: {t['coverage']:.3f} ok={t['ok']}", flush=True)
    for c in t["covered"]:
        print(f"  {'✓' if c['covered'] else '✗'} {c['item']}", flush=True)

    passed = ask_acc >= 0.8 and t["coverage"] >= 0.5
    print(f"\nSELFTEST {'PASS' if passed else 'FAIL'}: ask={ask_acc:.3f}(>=0.8) "
          f"task_cov={t['coverage']:.3f}(>=0.5)", flush=True)
    return 0 if passed else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ask", default=None)
    ap.add_argument("--task", default=None)
    ap.add_argument("--type", default="服务部署")
    ap.add_argument("--domain", default="web")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    ag = Agent()
    if a.selftest:
        return selftest(ag)
    if a.ask:
        ag.load()
        r = ag.ask(a.ask)
        print(json.dumps(r, ensure_ascii=False, indent=2) if a.json
              else f"答：{r['answer']}\n出处：{r['sources']}\nok={r['ok']}")
        return 0
    if a.task:
        ag.load()
        ag.exp.add_checklist(default_checklist(), force=True)
        r = ag.task(a.task, a.type, a.domain)
        print(json.dumps(r, ensure_ascii=False, indent=2) if a.json
              else f"方案：{r['answer']}\n覆盖={r['coverage']} ok={r['ok']}")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
