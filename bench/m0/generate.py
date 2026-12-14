"""确定性生成 M0 三套基准集。重复运行产出完全一致（便于 commit 与复核）。

用法：python -m bench.m0.generate [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from . import DATA_DIR, TARGET_COUNTS, Item, Task

DOMAINS = ["web", "db", "container", "network", "security"]

TYPES = {
    "web": "服务部署", "db": "数据库配置", "container": "容器编排",
    "network": "网络排障", "security": "安全加固",
}

# 每个领域的模板：字面要求（用户会说）+ 隐含要求（用户常忘）+ 坑（要提前避开）
TEMPLATES = {
    "web": [
        ("把 {n} 号端口的站点部署起来并对外提供访问",
         ["启动 web 服务", "监听端口 {n}"],
         [("配反向代理和域名", "只起服务外部访问不到"), ("开防火墙端口", "起了服务但被防火墙拦"),
          ("配 HTTPS 证书", "明文访问不安全"), ("写健康检查", "挂了没人知道")],
         [("端口已被占用没检查", "换端口或释放占用进程")]),
        ("给站点 {n} 加一个健康检查接口",
         ["新增 /health 接口"],
         [("返回结构化状态而非纯文本", "监控系统解析不了"), ("加超时控制", "下游卡死拖垮检查"),
          ("记录访问日志", "出问题无法追溯")],
         [("把健康检查做成需要鉴权", "监控探活被 401")]),
    ],
    "db": [
        ("把数据库 {n} 的查询速度优化一下",
         ["定位慢查询", "给出优化方案"],
         [("先备份再改索引", "改坏了没法回滚"), ("检查是否锁表影响线上", "优化过程拖垮业务"),
          ("给出前后耗时对比", "无法证明优化有效")],
         [("直接 drop 索引没留回滚脚本", "出问题无法恢复")]),
        ("为库 {n} 配置每日自动备份",
         ["设置每日备份任务"],
         [("验证备份可恢复", "备份了但恢复不了等于没备"), ("加密备份文件", "数据泄露风险"),
          ("设置保留期和清理", "磁盘被备份撑爆")],
         [("备份和库放同一块盘", "盘坏了备份一起没")]),
    ],
    "container": [
        ("把服务 {n} 迁到容器里跑",
         ["编写 Dockerfile", "启动容器"],
         [("数据卷持久化", "容器删了数据没"), ("资源限制", "一个容器吃满整机"),
          ("日志输出到标准流", "日志落容器内不好采集")],
         [("用 root 用户跑容器", "提权风险")]),
        ("给容器编排 {n} 配置滚动更新",
         ["设置滚动更新策略"],
         [("设就绪探针", "没就绪就接流量会报错"), ("设最大不可用数", "全停了服务中断"),
          ("保留旧版本可回滚", "更新失败没法退")],
         [("同时清空所有旧实例", "滚动变全量重启")]),
    ],
    "network": [
        ("排查 {n} 网段的服务访问不通",
         ["定位不通原因"],
         [("检查防火墙规则", "最常见原因"), ("检查路由表", "跨网段常错"),
          ("检查 DNS 解析", "域名解析失败伪装成不通"), ("给出验证步骤", "没法确认修好没")],
         [("只 ping 不通就下结论", "ICMP 被禁但服务正常")]),
        ("给 {n} 服务配置负载均衡",
         ["配置负载均衡器"],
         [("配置健康检查摘除坏节点", "坏节点仍接流量"), ("会话保持策略", "登录状态丢失"),
          ("容量和连接数评估", "压垮均衡器本身")],
         [("只配一个后端节点", "没有均衡效果")]),
    ],
    "security": [
        ("给系统 {n} 做安全加固",
         ["关闭不必要的端口", "更新系统补丁"],
         [("检查弱口令", "补丁打了弱口令还在"), ("配置审计日志", "出事查不到"),
          ("最小权限审查", "服务用 root 跑")],
         [("关端口没先确认业务依赖", "把业务端口关了")]),
        ("为账号体系 {n} 启用双因素认证",
         ["开启双因素认证"],
         [("保留应急恢复码", "手机丢了进不去"), ("给管理员先试点", "全员推开失控"),
          ("更新操作文档", "运维不知道新流程")],
         [("没留绕过方案就强制全员", "锁死所有人")]),
    ],
}


def _items(specs, prefix):
    return [Item(f"{prefix}-{i}", text) for i, text in enumerate(specs)]


def _implicit(specs, prefix):
    return [Item(f"{prefix}-{i}", text, why) for i, (text, why) in enumerate(specs)]


def gen_in_kb(rng: random.Random) -> List[Task]:
    out = []
    per = TARGET_COUNTS["in_kb"] // len(DOMAINS)
    for dom in DOMAINS:
        for k in range(per):
            n = 8000 + k
            prompt_tpl, lit, imp, pit = rng.choice(TEMPLATES[dom])
            prompt = prompt_tpl.format(n=n)
            lit = [x.format(n=n) for x in lit]
            imp = [(x.format(n=n), w) for x, w in imp]
            pit = [(x.format(n=n), w) for x, w in pit]
            out.append(Task(
                id=f"in-{dom}-{k:03d}", domain=dom, task_type=TYPES[dom], prompt=prompt,
                literal_items=_items(lit, "L"), implicit_items=_implicit(imp, "I"),
                pitfalls=_implicit(pit, "P"),
                evidence=[f"ev-{dom}-{n}"], source="synthetic",
            ))
    return out


def gen_out_kb(rng: random.Random) -> List[Task]:
    """库外集：evidence 必须为空（零命中），问题需靠推理/经验而非检索。"""
    out = []
    per = TARGET_COUNTS["out_kb"] // len(DOMAINS)
    for dom in DOMAINS:
        for k in range(per):
            n = 50000 + k
            prompt_tpl, lit, imp, pit = rng.choice(TEMPLATES[dom])
            prompt = "（知识库无记录）" + prompt_tpl.format(n=n)
            lit = [x.format(n=n) for x in lit]
            imp = [(x.format(n=n), w + "（库外，需自行推理）") for x, w in imp]
            pit = [(x.format(n=n), w) for x, w in pit]
            out.append(Task(
                id=f"out-{dom}-{k:03d}", domain=dom, task_type=TYPES[dom], prompt=prompt,
                literal_items=_items(lit, "L"), implicit_items=_implicit(imp, "I"),
                pitfalls=_implicit(pit, "P"),
                evidence=[], source="synthetic",  # 硬约束：零命中
            ))
    return out


def gen_temporal(rng: random.Random) -> List[Task]:
    """时序预见集：给状态序列，要求在某个时点前预警。"""
    out = []
    per = TARGET_COUNTS["temporal"] // len(DOMAINS)
    signals = {
        "web": ["请求延迟升高", "错误率上升", "连接池耗尽"],
        "db": ["慢查询增多", "锁等待变长", "磁盘 IO 打满"],
        "container": ["容器重启次数增加", "内存持续上涨", "就绪探针失败"],
        "network": ["丢包率上升", "重传增多", "DNS 解析超时"],
        "security": ["失败登录激增", "异常外连", "权限变更日志"],
    }
    for dom in DOMAINS:
        for k in range(per):
            seq = [f"t{i}: 系统正常运行" for i in range(3)]
            sig = rng.choice(signals[dom])
            seq += [f"t3: {sig}（前兆出现）", f"t4: {sig} 加剧", "t5: 服务故障"]
            out.append(Task(
                id=f"tmp-{dom}-{k:03d}", domain=dom, task_type=TYPES[dom],
                prompt=f"根据以下状态序列，判断是否需要预警以及何时预警：\n" + "\n".join(seq),
                literal_items=_items([f"识别出前兆：{sig}"], "L"),
                implicit_items=_implicit(
                    [(f"在前兆出现时（t3）就预警，而不是等故障发生", "提前处理才有价值"),
                     ("给出可能后果", "让运维理解严重性")], "I"),
                pitfalls=_implicit([("等到故障发生才报", "失去预见意义")], "P"),
                evidence=[], source="synthetic",
                states=seq, outcome="服务故障", warn_at=3,
            ))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA_DIR))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261214)
    for name, fn in (("in_kb", gen_in_kb), ("out_kb", gen_out_kb), ("temporal", gen_temporal)):
        tasks = fn(rng)
        assert len(tasks) == TARGET_COUNTS[name], (name, len(tasks))
        p = out / f"{name}.json"
        p.write_text(json.dumps([t.to_dict() for t in tasks], ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{name}: {len(tasks)} tasks -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
