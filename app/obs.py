"""请求级可观测性：request_id + 一行结构化日志。

为什么做：字节 JD 里写的是"**观测**"。可观测性最小实现就是两件事——
  1. 每个请求有一个 id，能把一次请求的所有日志串起来
  2. 关键分段有耗时，能回答"这个请求为什么慢"

不要一上来搞 logging 配置 + Handler + Formatter。一个 print(json.dumps(...))
就能 grep、能统计、能排序，够用且不会写错。等真的有日志收集系统再换。
"""

import json
import uuid
from datetime import datetime


def new_request_id() -> str:
    """生成 8 位短 id。太长不方便 man 看日志，8 位对单机足够了。

    TODO(你): uuid.uuid4().hex[:8]
    """
    return uuid.uuid4().hex[:8]


def log_event(**fields) -> None:
    """打一行 JSON 到 stdout。

    要求：
      - 自动补 "ts"（ISO 格式，精确到秒即可）
      - 字段名用英文短名（rid / session / steps / total_ms / cache_hit），
        **不要用中文键名**——日志解析和 grep 会难受
      - ensure_ascii=False，否则中文会变成 \\uXXXX
      - 一行一条，不要 pretty print

    TODO(你): 实现。
    """
    fields["ts"] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    print(json.dumps(fields,ensure_ascii=False))
