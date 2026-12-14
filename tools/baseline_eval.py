"""完成度基线对照：裸底座 vs 底座 + 检查表/案例注入。

对应 DESIGN.md M2.5 / docs/REPORT.md 下一步。用真模型（Qwen3-1.7B）跑 M0 子集，
完成度判定**外部锚定**（规则匹配检查项是否出现在回答里），不靠模型自评。

用法（GPU venv，清 PYTHONPATH）：
  unset PYTHONPATH
  KSR_CHAT_MODEL=A:/default-workspace/qwen3-1.7b \
  .venv-gpu/Scripts/python.exe tools/baseline_eval.py \
      --split in_kb --limit 40 --mode both --out work/baseline

设计约束：
- 每条任务独立生成，结果逐条落盘（可中断续跑）。
- 默认 max_new_tokens 受控，避免 P40 上长生成拖死。
- 不做训练，只测"注入经验层"带来的完成度变化。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.m0 import Task, load  # noqa: E402
from ksr.experience import CheckItem, Checklist, ExperienceStore, Pitfall  # noqa: E402

MODEL_PATH = os.environ.get("KSR_CHAT_MODEL", r"A:\default-workspace\qwen3-0.6b")


def build_experience_store(root: Path) -> ExperienceStore:
    """把 M0 的检查表结构转成经验体（检查表主动注入）。"""
    st = ExperienceStore(root)
    tasks = load("in_kb")
    seen = set()
    for t in tasks:
        key = (t.task_type, t.domain)
        if key in seen:
            continue
        seen.add(key)
        cl = Checklist(
            id=f"cl-{t.domain}", task_type=t.task_type, domain=t.domain,
            items=[CheckItem(i.id, i.text, "rule") for i in t.literal_items + t.implicit_items],
            pitfalls=[Pitfall(p.id, p.text, "", p.why or p.avoid) for p in t.pitfalls],
            tests_passed=True,
        )
        # 直接构建（跳过 tests 门槛在基准数据本身已保证）
        st.checklists[cl.id] = cl
    st._save_checklists()
    return st


def render_prompt(task: Task, with_exp: bool, store: ExperienceStore | None) -> str:
    head = "你是一个运维助手。请针对下面的任务给出完整、可执行的回答，逐条覆盖所有要点。\n\n"
    body = f"任务：{task.prompt}\n"
    if not with_exp or store is None:
        return head + body + "\n回答："
    cls = store.checklist_for(task.task_type, task.domain)
    if not cls:
        return head + body + "\n回答："
    cl = cls[0]
    exp = "\n[本类任务必须覆盖的要点]\n"
    for i in cl.items:
        exp += f"- {i.text}\n"
    if cl.pitfalls:
        exp += "[常见坑，需提前避开]\n"
        for p in cl.pitfalls:
            exp += f"- {p.text}" + (f"（{p.avoidance}）" if p.avoidance else "") + "\n"
    return head + exp + "\n" + body + "\n回答："


def judge(text: str, task: Task) -> Dict[str, bool]:
    """外部锚定判定：检查项的关键片段是否出现在回答中。

    保守设计：抽 2-3 个锚点，要求"数字/专有标记"类硬锚点优先命中，
    中文词命中作辅助。不做语义理解（避免自评），所以是下界估计。

    注意：这里命中只表示"提到了要点"，不等于"给出了可执行方案"。
    exp 模式因为清单被注入 prompt，复述会抬高命中——复述率另见 echo_rate()。
    """
    resp = text.lower()
    done: Dict[str, bool] = {}
    for group in (task.literal_items, task.implicit_items, task.pitfalls):
        for it in group:
            s = it.text.lower()
            hard = re.findall(r"\d+|/[a-z_]+|[a-z_]{3,}", s)      # 数字、路径、英文专名
            # 中文用 2-3 字滑窗取多个片段：整串长词用 {2,4} 只会切出 1 个 token，
            # 导致"要求 >=2 命中"的判据对长中文项永远不成立（实测踩过）。
            han = re.findall(r"[\u4e00-\u9fff]+", s)
            soft = []
            for seg in han:
                soft += [seg[i:i+2] for i in range(len(seg) - 1)]
                if len(seg) >= 3:
                    soft += [seg[i:i+3] for i in range(len(seg) - 2)]
            if hard:
                done[it.id] = any(h in resp for h in hard)
            elif soft:
                hits = sum(1 for w in dict.fromkeys(soft) if w in resp)
                done[it.id] = hits >= 2
            else:
                done[it.id] = False
    return done


def echo_rate(text: str, task: Task) -> float:
    """复述率：回答里检查项原文被逐字照抄的比例。

    高复述率意味着"注入清单→照抄"而非"理解后自主完成"，是完成度数字的折扣项。
    判定：检查项去掉标点后整串出现在回答里。
    """
    clean = lambda s: re.sub(r"[^\w\u4e00-\u9fff]", "", s.lower())
    resp = clean(text)
    items = task.literal_items + task.implicit_items + task.pitfalls
    if not items:
        return 0.0
    echoed = sum(1 for it in items if clean(it.text) and clean(it.text) in resp)
    return round(echoed / len(items), 4)


def gen(model, tok, prompt: str, max_new: int) -> str:
    """必须走 chat template：这个 Qwen3 是裸权重，纯文本续写会产生网页片段，
    chatui.py 用 apply_chat_template 才得到正常的助手回答。"""
    import torch
    msgs = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id,
                             eos_token_id=tok.eos_token_id)
    res = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    # Qwen3 的 <think> 是内部推理，不算交付内容；判定只看最终回答。
    if "</think>" in res:
        res = res.split("</think>", 1)[1]
    elif "<think>" in res:
        res = res.split("<think>", 1)[1]
    return res.strip()


def run(split: str, limit: int, mode: str, max_new: int, work: Path, batch_tag: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tasks = load(split)[:limit]
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.float16, device_map="cuda:0", low_cpu_mem_usage=True)
    model.eval()
    print(f"loaded {MODEL_PATH} on cuda:0", flush=True)

    store = build_experience_store(work / "experience") if mode in ("both", "exp") else None
    modes = ["bare", "exp"] if mode == "both" else [mode]

    results = []
    outfile = work / f"baseline_{split}_{batch_tag}.jsonl"
    for idx, t in enumerate(tasks):
        row = {"id": t.id, "domain": t.domain, "task_type": t.task_type}
        for m in modes:
            prompt = render_prompt(t, m == "exp", store)
            t0 = time.time()
            try:
                text = gen(model, tok, prompt, max_new)
            except Exception as ex:  # noqa: BLE001
                text = ""
                print(f"  ERROR {t.id}/{m}: {type(ex).__name__}: {ex}", flush=True)
            done = judge(text, t)
            row[m] = {
                "text": text[:500],
                "done": done,
                "echo_rate": echo_rate(text, t),
                "sec": round(time.time() - t0, 2),
            }
        results.append(row)
        outfile.parent.mkdir(parents=True, exist_ok=True)
        with outfile.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if (idx + 1) % 5 == 0 or idx == len(tasks) - 1:
            print(f"  [{idx+1}/{len(tasks)}] done -> {outfile}", flush=True)

    # 汇总
    for m in modes:
        n = len(results)
        lit = sum(sum(r[m]["done"].get(i.id, False) for i in t.literal_items) /
                  max(1, len(t.literal_items)) for r, t in zip(results, tasks)) / n
        imp = sum(sum(r[m]["done"].get(i.id, False) for i in t.implicit_items) /
                  max(1, len(t.implicit_items)) for r, t in zip(results, tasks)) / n
        pit = sum(sum(r[m]["done"].get(i.id, False) for i in t.pitfalls) /
                  max(1, len(t.pitfalls)) for r, t in zip(results, tasks)) / n
        echo = sum(r[m].get("echo_rate", 0.0) for r in results) / n
        print(f"[{m}] intent={lit:.3f} implicit={imp:.3f} pitfall={pit:.3f} "
              f"echo_rate={echo:.3f} n={n}", flush=True)
        print(f"     注：echo_rate 高=照抄注入清单，命中率需按此折扣解读", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="in_kb", choices=["in_kb", "out_kb", "temporal"])
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--mode", default="both", choices=["bare", "exp", "both"])
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--out", default=str(ROOT / "work" / "baseline"))
    ap.add_argument("--tag", default="run1")
    a = ap.parse_args()
    run(a.split, a.limit, a.mode, a.max_new, Path(a.out), a.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
