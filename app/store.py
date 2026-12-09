"""会话持久化：SQLite 替代进程内 dict。

为什么做这件事（三个理由，都是 JD 关键词）：
  1. 现在 `memory._sessions` 是内存 dict，**进程一重启，所有会话历史归零**。
  2. 涂鸦的 JD 明确要"基础后端工程能力（接口开发、**数据库**、缓存、日志）"——内存 dict 不算数据库。
  3. 单机 demo 用 SQLite 是最优解：零运维、单文件、标准 SQL。上生产换 Postgres 只需换驱动。

表设计（一行一个会话）：
    sessions(
        session_id  TEXT PRIMARY KEY,
        summary     TEXT NOT NULL DEFAULT '',
        messages    TEXT NOT NULL DEFAULT '[]',   -- JSON 数组
        updated_at  TEXT NOT NULL
    )

**为什么 messages 存 JSON 而不是拆成 messages 表？**
因为访问模式是"按 session 整体读写"——每次取全部历史、每次写全部历史，
从来不需要"按消息 id 查"或"按时间窗口查"。**按访问模式建表**，不要按范式建表。
如果以后要做"分析用户提问分布"这类按 message 维度的查询，再拆表（面试可以这么答）。

**一个必须知道的坑：线程安全。**
`main.py` 的路由是 `def`（FastAPI 会丢到线程池跑），多个请求可能是不同线程。
sqlite3 的 connection **默认不能跨线程使用**（`check_same_thread=True`），
所以要么每个请求新建连接，要么每个线程一个连接（threading.local）。
这个文件采用前者：连接开销很小（<1ms），不值得为复用引入锁。
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/app.db")


def _conn() -> sqlite3.Connection:
    """开一个新连接。

    TODO(你): 实现。要点：
      - sqlite3.connect(DB_PATH, timeout=5)   并发写时别立刻报 database is locked
      - conn.execute("PRAGMA journal_mode=WAL")  读写并发更好（默认是 delete 模式）
      - conn.row_factory = sqlite3.Row         让结果能按列名取值，比 tuple[0] 可读
      - DB_PATH.parent.mkdir(parents=True, exist_ok=True)  首次运行 data/ 可能不存在
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)   # 确保 data/ 存在
    conn = sqlite3.connect(DB_PATH, timeout=5)          # 并发写时先等5秒
    conn.execute("PRAGMA journal_mode=WAL")             # SQLite 日志模式 可以并发读写
    conn.row_factory = sqlite3.Row                      # 可以按列名取值
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """建表（幂等，用 CREATE TABLE IF NOT EXISTS）。

    在服务启动时和 `python -m app.store` 时调用。

    TODO(你): 实现上面的表结构。updated_at 用 ISO 格式字符串即可。
    """
    with _conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id  TEXT PRIMARY KEY,
                summary     TEXT NOT NULL DEFAULT '',
                messages    TEXT NOT NULL DEFAULT '[]',
                updated_at  TEXT NOT NULL
            )
        """)


def load_session(session_id: str) -> dict:
    """读一个会话，返回 {"summary": str, "messages": list[dict]}。

    - 不存在时返回空会话 {"summary": "", "messages": []}，**不要抛异常**
      （调用方是 memory.get_context，新会话是正常情况，不是错误）
    - messages 列存的是 JSON 字符串，要 json.loads 回来

    TODO(你): 实现。
    """
    with _conn() as conn:
        row = conn.execute(
            "SELECT summary, messages FROM sessions WHERE session_id = ?",(session_id,)
        ).fetchone()
        if not row:
            return {"summary": "", "messages": []}
        return {
            "summary": row["summary"],
            "messages": json.loads(row["messages"] or "[]")
        }

def save_session(session_id: str, summary: str, messages: list[dict]) -> None:
    """整行写入（不存在则插入，存在则覆盖）。

    SQL 用 UPSERT：
        INSERT INTO sessions(session_id, summary, messages, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(session_id) DO UPDATE SET
            summary = excluded.summary,
            messages = excluded.messages,
            updated_at = excluded.updated_at

    TODO(你): 实现。别忘了 conn.commit()。
    """
    messages_json = json.dumps(messages, ensure_ascii=False)
    updated_at = datetime.now(timezone.utc).isoformat()
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO sessions (session_id, summary, messages, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                summary = excluded.summary,
                messages = excluded.messages,
                updated_at = excluded.updated_at
            """,
            (session_id, summary, messages_json, updated_at),
        )
        conn.commit()


def delete_session(session_id: str) -> None:
    """删一个会话。TODO(你): 实现。"""
    with _conn() as conn:
        conn.execute(
            "DELETE FROM sessions WHERE session_id = ?", (session_id,)
        )
        conn.commit()

def clear_all() -> None:
    """清空所有会话（测试用）。TODO(你): 实现。"""
    with _conn() as conn:
        conn.execute("DELETE FROM sessions;")
        conn.commit()


if __name__ == "__main__":
    # 自测：建库 → 写 → 读 → 删
    init_db()
    save_session("demo", "这是一段摘要", [{"role": "user", "content": "你好"}])
    print(load_session("demo"))
    print(load_session("不存在的会话"))
    delete_session("demo")
    print(load_session("demo"))
