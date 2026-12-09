"""检索结果缓存（进程内 LRU）。

为什么做：涂鸦 JD 明确要"缓存"。而且检索是最适合缓存的一层——
同一个 query 反复问（用户追问、评测重跑）时，每次都做一遍向量化 + 全量余弦是浪费。

**唯一真正的坑：缓存 key 必须包含索引版本。**
否则你重建索引后，同样的 query 还在返回旧结果。这个 bug 不报错，
只会在评测里表现为"改了切分但指标一点没变"，能查一整天。
"""
import copy
import threading
from collections import OrderedDict
from pathlib import Path

MAX_ENTRIES = 200          # 上限，超了就淘汰最久未用的

# OrderedDict 而不是普通 dict：LRU 需要 move_to_end / popitem(last=False)
_cache: OrderedDict = OrderedDict()

_stats = {"hit": 0, "miss": 0}

# main.py 的路由是 def，FastAPI 会丢进线程池并发执行；OrderedDict 的
# move_to_end / popitem 不是原子操作，多线程下会抛 RuntimeError: OrderedDict mutated
# during iteration 或悄悄写坏 LRU 顺序。所有读写都要在同一把锁里。
_lock = threading.Lock()


def index_version(index_path: Path) -> str:
    """用文件 mtime 当索引版本号：重建索引 → mtime 变 → 缓存自然失效。

    TODO(你): 实现。要点：
      - index_path.stat().st_mtime 取浮点秒，转 int 即可
      - 文件不存在时返回 "0"（首次运行还没建索引）
    """
    if not index_path.exists():
        return "0"
    return str(int(index_path.stat().st_mtime))


def make_key(query: str, top_k: int, version: str) -> tuple:
    """缓存 key。

    query 要 strip()——前后空格不同但语义相同的 query 不该算两个 key。

    TODO(你): 返回 (version, query.strip(), top_k) 三元组。
    """
    return (version, query.strip(), top_k)


def get(key: tuple) -> list | None:
    """读缓存。命中返回结果并把该 key 移到队尾（标记为最近使用），未命中返回 None。

    TODO(你): 实现。注意 _stats 里分别累加 hit / miss。
    """
    with _lock:
        if key in _cache:
            _stats["hit"] += 1
            _cache.move_to_end(key)     # 命中后移到末尾，表示最近使用过
            return copy.deepcopy(_cache[key])
        _stats["miss"] += 1
        return None


def put(key: tuple, value: list) -> None:
    """写缓存。超过 MAX_ENTRIES 时淘汰最久未用的那个。

    TODO(你): 实现。要点：
      - _cache[key] = value
      - _cache.move_to_end(key)   把它标记为最新
      - 超限时 _cache.popitem(last=False) 弹出最旧的
    """
    with _lock:
        _cache[key] = value
        _cache.move_to_end(key)     # 标记为最新

        if len(_cache) > MAX_ENTRIES:
            _cache.popitem(last=False)  # last=False: 弹出最前面的，即最久没用的
    


def stats() -> dict:
    """返回 {"hit": n, "miss": n, "hit_rate": 0.xx, "size": n}。

    整个快照都在锁内取，避免并发下 hit/miss/size 来自不同时刻。
    """
    with _lock:
        hit, miss, size = _stats["hit"], _stats["miss"], len(_cache)
    total = hit + miss
    return {
        "hit": hit,
        "miss": miss,
        "hit_rate": round(hit / total, 4) if total else 0.0,
        "size": size,
    }


def clear() -> None:
    """清空缓存与计数（评测/测试用）。"""
    with _lock:
        _cache.clear()
        _stats["hit"] = 0
        _stats["miss"] = 0
