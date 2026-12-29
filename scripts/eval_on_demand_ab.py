"""Paired cloud A/B. A = full recognition, B = on demand. Fresh files only."""

import asyncio
import json
import os
import random
from dataclasses import replace
from pathlib import Path

import eval_intent_ab as ab

# Keep the v2 reference cases, add different phrasings, languages and fact targets.
_VARIANTS = {
    1: "您好|早上好|hello|hi|你好呀",
    2: "请列出所有已收录的资料文件名|Show me the filenames in this collection.|知识库是否包含 policy_a.md？请列出目录",
    3: "酒店住宿费用超过报销额度前的日限额是多少元？|What is the daily accommodation reimbursement limit?|差旅住宿每日的限额为多少？",
    4: "配额耗尽时返回哪个错误码和 HTTP 状态？|Find ERR_QUOTA_EXCEEDED and its HTTP status.|ERR_QUOTA_EXCEEDED 对应的 HTTP 码是什么？请同时写出错误名称",
    5: "概述 http_errors.md 的 HTTP 错误和心跳超时规则|请阅读 http_errors.md，总结各状态码和 Worker 超时秒数|Summarize the status codes and worker timeout in http_errors.md.",
    6: "Conv2d 中前向加速和反向梯度缩放分别调用哪个函数？|Explain Conv2d forward fast path and backward gradient scaling with function names.|Conv2d 前向打开 Winograd 和反向时具体调用哪些函数？",
    7: "请追踪 Conv2d.forward 的直接上游调用者，写出类名|Which class calls Conv2d.forward?|从调用图找出哪个模块调用了 Conv2d.forward",
    8: "请列出 engine/conv.py 三个修订并逐版对比前向分支和构造参数|List revisions of engine/conv.py and compare rev-v1 through rev-v3 including algorithm and parameters.",
    9: "分析 engine/conv.py 的 rev-v1 到 rev-v3 的算法差异以及调用链中受影响的类|Compare rev-v1 and rev-v3 of engine/conv.py and trace the affected caller class.",
    10: "退货申请时限的两种说法有冲突吗？分别是多少天？|Do both refund policies agree on the return window in days?|两份政策对签收后最晚申请退货的时间是怎么规定的，能否一致？",
    11: "那它的 backward 调了哪个梯度缩放函数？|这个类的反向梯度缩放是怎么做的？|And what helper scales gradients in its backward pass?",
    12: "前面提到的住宿每天可以报销多少钱？|再说一下最初聊的住宿日限额|第一轮的住宿报销标准具体是多少元？",
    13: "换个话题，医疗冷链要求保持几度到几度？|What is the cold-chain temperature range?|冷链箱允许的最低和最高温度各是多少？",
    14: "HTTP 404 表示什么？|状态码 404 是不是表示资源不存在？",
    15: "？？？|!!!|...!",
    16: "回到上个库的住宿报销限额，具体是多少？|刚刚说的差旅酒店每日报销上限呢？|What was that daily hotel reimbursement cap again?",
    17: "您好，夜班应急通信使用哪个频道？|Hi, which emergency radio channel should the harbor use?|早上好，请告诉我海港夜间值守用的无线电频道",
    18: "帮忙查一下 Worker 默认心跳超时的秒数|分布式 Worker 默认心跳超时时间是多少秒？",
}
_FACTS = {
    "kb-alpha": [
        (
            "总监",
            "超出住宿报销上限需要谁特批？|超额住宿费的审批人是谁？|差旅住宿超支由谁负责特批？",
        ),
        ("外包装", "退货时需要保持什么完好？|标准商品退货的包装要求是什么？"),
        (
            "15",
            "医疗冷链箱超温告警的时间阈值是多少分钟？|冷链运输箱持续超温多少分钟才会自动告警？|What is the cold chain overtemperature alarm delay in minutes?",
        ),
        (
            "3",
            "工作节点摘除前连续丢失心跳的次数是多少？|How many consecutive missed worker heartbeats trigger removal?|分布式 Worker 连续心跳丢失几次会被摘除？",
        ),
        (
            "429",
            "租户配额用尽时返回的状态码是多少？|What is the HTTP status for exhausted tenant quota?|租户超额的 HTTP 响应码是什么？",
        ),
        (
            "502",
            "上游网关错误的状态码是多少？|What is the HTTP code for an upstream gateway error?",
        ),
        ("200", "请求成功的状态码是什么？|What is the success status in the HTTP reference?"),
        (
            "404",
            "请求的资源不存在时返回的 HTTP 码是什么？|What is the HTTP status for a missing resource?",
        ),
        (
            "ERR_QUOTA_EXCEEDED",
            "查找ERR_QUOTA_EXCEEDED|Locate ERR_QUOTA_EXCEEDED|精确查找ERR_QUOTA_EXCEEDED",
        ),
    ],
    "kb-beta": [
        (
            "PORT-762",
            "授权码头代号是什么？|What is the authorized dock code?|海港夜班允许使用的码头编号是什么？|定位PORT-762|Find PORT-762",
        ),
        (
            "47",
            "压力容器安全截止值是多少？|What is the pressure vessel safety cutoff in kPa?|海港夜班压力容器必须停泵的阈值是多少？",
        ),
        (
            "VHF-13",
            "应急无线电通信频道是什么？|What is the emergency radio channel?|搜索VHF-13|Look up VHF-13",
        ),
        ("泄压", "超过压力容器安全截止值要采取什么措施？|压力超限后除了停泵还需要做什么？"),
    ],
}


def dataset():
    cases = list(ab._AB_CASES)
    for i, texts in _VARIANTS.items():
        for q in texts.split("|"):
            cases.append(replace(cases[i - 1], id=f"P{len(cases):03}", query=q))
    for kb, facts in _FACTS.items():
        for key, texts in facts:
            for q in texts.split("|"):
                cases.append(
                    replace(
                        cases[2],
                        id=f"F{len(cases):03}",
                        query=q,
                        kb=kb,
                        expected_substrings=(key,),
                        expected_tools=("bm25", "dense", "grep_text", "read_context", "hybrid"),
                    )
                )
    if len(cases) < 100 or len({c.query for c in cases}) != len(cases):
        raise ValueError("Need at least 100 distinct questions")
    return cases


def schedule():
    cases = dataset()
    for trial in range(3):
        indices = list(range(len(cases)))
        random.Random(4200 + trial).shuffle(indices)
        yield [(trial, cases[i], "AB" if (trial + i) % 2 == 0 else "BA") for i in indices]


async def main(output):
    profile, settings = ab._resolve_cloud_profile()
    rounds = list(schedule())
    print(profile.model, len(rounds[0]), flush=True)
    transport = ab.HttpxJsonTransport(persistent=True)
    slots = asyncio.Semaphore(6)
    try:

        async def pair(trial, case, order):
            async with slots:
                for arm in order:
                    result = await ab._run_ab_arm(
                        arm_name=arm,
                        enable_intent=True,
                        on_demand=arm == "B",
                        profile=profile,
                        settings=settings,
                        transport=transport,
                        cases=(case,),
                    )
                    row = result["cases"][0]
                    row.update(arm=arm, trial=trial, order=order, model=profile.model)
                    print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                    print(
                        trial,
                        case.id,
                        arm,
                        row.get("routing_mode"),
                        row.get("elapsed_ms"),
                        row.get("answer_correct"),
                        row.get("error", ""),
                        flush=True,
                    )
        for batch in rounds:
            await asyncio.gather(*(pair(*args) for args in batch))
    finally:
        await transport.aclose()


if __name__ == "__main__":
    with Path(os.environ["KW_EVAL_OUTPUT"]).open("x", encoding="utf-8") as stream:
        asyncio.run(main(stream))
