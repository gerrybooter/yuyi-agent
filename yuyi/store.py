"""SQLite 只保存事实与操作记录，判断逻辑见 memory.py。"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from uuid import uuid4


def uid():
    return uuid4().hex


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def dumps(value):
    return json.dumps(value, ensure_ascii=False)


MEMORY_MIGRATIONS = (
    ("interaction_note", "TEXT NOT NULL DEFAULT ''"),
    ("habit_mode", "TEXT NOT NULL DEFAULT ''"),
    ("consolidated", "INTEGER NOT NULL DEFAULT 0"),
    ("embedding_json", "TEXT"),
)


class Store:
    def __init__(self, path):
        self.path = str(path)
        with self.connect() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS workspaces (
              id TEXT PRIMARY KEY, name TEXT NOT NULL, strategy TEXT NOT NULL,
              user_id TEXT NOT NULL, companion_id TEXT NOT NULL, created_at TEXT NOT NULL,
              clock_days REAL NOT NULL DEFAULT 0, summary TEXT NOT NULL DEFAULT '',
              summary_dirty INTEGER NOT NULL DEFAULT 1,
              holistic_mode TEXT NOT NULL DEFAULT 'standard');
            CREATE TABLE IF NOT EXISTS sessions (
              id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspaces(id),
              title TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS messages (
              id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspaces(id),
              session_id TEXT NOT NULL REFERENCES sessions(id), role TEXT NOT NULL,
              content TEXT NOT NULL, created_at TEXT NOT NULL, request_id TEXT,
              UNIQUE(session_id,role,request_id));
            CREATE TABLE IF NOT EXISTS memories (
              id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspaces(id),
              kind TEXT NOT NULL, memory_key TEXT NOT NULL, content TEXT NOT NULL,
              topics TEXT NOT NULL, emotion TEXT NOT NULL, scope TEXT NOT NULL,
              interaction_note TEXT NOT NULL DEFAULT '', habit_mode TEXT NOT NULL DEFAULT '',
              consolidated INTEGER NOT NULL DEFAULT 0, embedding_json TEXT,
              importance REAL NOT NULL, confidence REAL NOT NULL, event_time TEXT,
              base_strength REAL NOT NULL, half_life_days REAL NOT NULL,
              strength_at TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
              status TEXT NOT NULL DEFAULT 'active', supersedes TEXT,
              retrieval_count INTEGER NOT NULL DEFAULT 0, last_retrieved TEXT);
            CREATE INDEX IF NOT EXISTS memories_scope ON memories(workspace_id,status);
            CREATE TABLE IF NOT EXISTS memory_sources (
              id TEXT PRIMARY KEY, memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
              message_id TEXT NOT NULL REFERENCES messages(id), quote TEXT NOT NULL,
              event_id TEXT, independent INTEGER NOT NULL DEFAULT 0,
              UNIQUE(memory_id,message_id));
            CREATE TABLE IF NOT EXISTS memory_changes (
              id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspaces(id),
              memory_id TEXT REFERENCES memories(id) ON DELETE CASCADE, action TEXT NOT NULL,
              reason TEXT NOT NULL, before_json TEXT, after_json TEXT, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS turns (
              id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspaces(id),
              session_id TEXT NOT NULL REFERENCES sessions(id), request_id TEXT NOT NULL,
              user_message_id TEXT NOT NULL REFERENCES messages(id), assistant_message_id TEXT,
              status TEXT NOT NULL, debug_json TEXT NOT NULL DEFAULT '{}',
              created_at TEXT NOT NULL, UNIQUE(session_id,request_id));
            CREATE TABLE IF NOT EXISTS llm_calls (
              id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, request_id TEXT NOT NULL,
              stage TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
              input_tokens INTEGER, output_tokens INTEGER, latency_ms REAL NOT NULL,
              success INTEGER NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS mind_buffer (
              id TEXT PRIMARY KEY,
              workspace_id TEXT NOT NULL REFERENCES workspaces(id),
              session_id TEXT NOT NULL REFERENCES sessions(id),
              source_message_id TEXT NOT NULL REFERENCES messages(id),
              loop_key TEXT NOT NULL,
              topic TEXT NOT NULL DEFAULT '',
              summary TEXT NOT NULL,
              evidence_quote TEXT NOT NULL,
              kind TEXT NOT NULL DEFAULT 'open_loop',
              salience REAL NOT NULL DEFAULT 0.65,
              status TEXT NOT NULL DEFAULT 'pending',
              earliest_at TEXT NOT NULL,
              expires_at TEXT NOT NULL,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL,
              last_checked_at TEXT,
              delivered_at TEXT,
              delivered_session_id TEXT,
              delivered_message_id TEXT,
              decision_reason TEXT NOT NULL DEFAULT '',
              thread_key TEXT NOT NULL DEFAULT '');
            CREATE INDEX IF NOT EXISTS mind_buffer_scope ON mind_buffer(workspace_id,status);
            CREATE TABLE IF NOT EXISTS ongoing_threads (
              id TEXT PRIMARY KEY,
              workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
              thread_key TEXT NOT NULL,
              title TEXT NOT NULL,
              current_status TEXT NOT NULL DEFAULT 'ongoing',
              last_confirmed_fact TEXT NOT NULL,
              last_confirmed_date TEXT NOT NULL,
              last_confirmed_at TEXT NOT NULL,
              source_message_ids_json TEXT NOT NULL DEFAULT '[]',
              evidence_quotes_json TEXT NOT NULL DEFAULT '[]',
              linked_card_ids_json TEXT NOT NULL DEFAULT '[]',
              history_json TEXT NOT NULL DEFAULT '[]',
              updated_at TEXT NOT NULL,
              UNIQUE(workspace_id, thread_key));
            CREATE INDEX IF NOT EXISTS ongoing_threads_scope ON ongoing_threads(workspace_id,current_status);
            CREATE TABLE IF NOT EXISTS recall_ledger (
              id TEXT PRIMARY KEY,
              workspace_id TEXT NOT NULL REFERENCES workspaces(id),
              session_id TEXT NOT NULL REFERENCES sessions(id),
              memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
              turn_index INTEGER NOT NULL,
              delivered_at TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS recall_ledger_lookup ON recall_ledger(workspace_id,session_id,memory_id,turn_index);
            CREATE TABLE IF NOT EXISTS memory_rejections (
              id TEXT PRIMARY KEY,
              workspace_id TEXT NOT NULL REFERENCES workspaces(id),
              kind TEXT NOT NULL,
              memory_key TEXT NOT NULL,
              content_norm TEXT NOT NULL,
              content_preview TEXT NOT NULL,
              reason TEXT NOT NULL,
              source_memory_id TEXT,
              created_at TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS memory_rejections_scope ON memory_rejections(workspace_id,kind,memory_key);
            CREATE TABLE IF NOT EXISTS timeline_footprints (
              id TEXT PRIMARY KEY,
              workspace_id TEXT NOT NULL REFERENCES workspaces(id),
              day_key TEXT NOT NULL,
              summary TEXT NOT NULL,
              vibe TEXT NOT NULL DEFAULT '',
              message_count INTEGER NOT NULL DEFAULT 0,
              last_message_id TEXT NOT NULL,
              last_message_at TEXT NOT NULL,
              source_kind TEXT NOT NULL DEFAULT 'rule',
              updated_at TEXT NOT NULL,
              UNIQUE(workspace_id, day_key));
            CREATE INDEX IF NOT EXISTS timeline_footprints_scope ON timeline_footprints(workspace_id,day_key);
            CREATE TABLE IF NOT EXISTS digital_life_notes (
              id TEXT PRIMARY KEY,
              workspace_id TEXT NOT NULL REFERENCES workspaces(id),
              day_key TEXT NOT NULL,
              source_name TEXT NOT NULL,
              source_title TEXT NOT NULL,
              source_url TEXT NOT NULL,
              summary TEXT NOT NULL,
              thought TEXT NOT NULL,
              created_at TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS digital_life_scope ON digital_life_notes(workspace_id,day_key,created_at);
            CREATE TABLE IF NOT EXISTS profile_signals (
              message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
              signal TEXT NOT NULL, scope TEXT NOT NULL, explicit INTEGER NOT NULL,
              quote TEXT NOT NULL, origin TEXT NOT NULL,
              PRIMARY KEY(message_id, signal, scope));
            CREATE TABLE IF NOT EXISTS holistic_state (
              workspace_id TEXT PRIMARY KEY REFERENCES workspaces(id) ON DELETE CASCADE,
              user_model TEXT NOT NULL DEFAULT '',
              relationship_model TEXT NOT NULL DEFAULT '',
              self_model TEXT NOT NULL DEFAULT '',
              recent_digest TEXT NOT NULL DEFAULT '',
              evidence_json TEXT NOT NULL DEFAULT '[]',
              claims_json TEXT NOT NULL DEFAULT '[]',
              structured_sections_json TEXT NOT NULL DEFAULT '[]',
              pending_tail_json TEXT NOT NULL DEFAULT '[]',
              last_reviewed_msg_rowid INTEGER NOT NULL DEFAULT 0,
              rebuild_active INTEGER NOT NULL DEFAULT 0,
              rebuild_cursor_rowid INTEGER NOT NULL DEFAULT 0,
              review_retry_count INTEGER NOT NULL DEFAULT 0,
              review_retry_anchor TEXT NOT NULL DEFAULT '',
              turns_since_review INTEGER NOT NULL DEFAULT 0,
              dirty INTEGER NOT NULL DEFAULT 0,
              batch_pending INTEGER NOT NULL DEFAULT 0,
              version INTEGER NOT NULL DEFAULT 0,
              updated_at TEXT NOT NULL);
            """)
            ws_columns = {row["name"] for row in db.execute("PRAGMA table_info(workspaces)")}
            if "profile_enabled" not in ws_columns:
                db.execute("ALTER TABLE workspaces ADD COLUMN profile_enabled INTEGER NOT NULL DEFAULT 1")
            if "demo_only" not in ws_columns:
                db.execute("ALTER TABLE workspaces ADD COLUMN demo_only INTEGER NOT NULL DEFAULT 0")
            if "holistic_mode" not in ws_columns:
                db.execute("ALTER TABLE workspaces ADD COLUMN holistic_mode TEXT NOT NULL DEFAULT 'standard'")
            # Keep the request and its effective history boundary even if generation
            # fails before a debug snapshot exists. NULL identifies pre-0.6.1 turns.
            turn_columns = {row["name"] for row in db.execute("PRAGMA table_info(turns)")}
            for name in ("history_mode", "past_policy"):
                if name not in turn_columns:
                    db.execute(f"ALTER TABLE turns ADD COLUMN {name} TEXT")
            if "control_receipt_json" not in turn_columns:
                db.execute("ALTER TABLE turns ADD COLUMN control_receipt_json TEXT NOT NULL DEFAULT ''")
            holistic_cols = {row["name"] for row in db.execute("PRAGMA table_info(holistic_state)")}
            if "batch_pending" not in holistic_cols:
                db.execute("ALTER TABLE holistic_state ADD COLUMN batch_pending INTEGER NOT NULL DEFAULT 0")
            if "claims_json" not in holistic_cols:
                db.execute("ALTER TABLE holistic_state ADD COLUMN claims_json TEXT NOT NULL DEFAULT '[]'")
            if "structured_sections_json" not in holistic_cols:
                db.execute("ALTER TABLE holistic_state ADD COLUMN structured_sections_json TEXT NOT NULL DEFAULT '[]'")
            if "pending_tail_json" not in holistic_cols:
                db.execute("ALTER TABLE holistic_state ADD COLUMN pending_tail_json TEXT NOT NULL DEFAULT '[]'")
            if "rebuild_active" not in holistic_cols:
                db.execute("ALTER TABLE holistic_state ADD COLUMN rebuild_active INTEGER NOT NULL DEFAULT 0")
            if "rebuild_cursor_rowid" not in holistic_cols:
                db.execute("ALTER TABLE holistic_state ADD COLUMN rebuild_cursor_rowid INTEGER NOT NULL DEFAULT 0")
            if "review_retry_count" not in holistic_cols:
                db.execute("ALTER TABLE holistic_state ADD COLUMN review_retry_count INTEGER NOT NULL DEFAULT 0")
            if "review_retry_anchor" not in holistic_cols:
                db.execute("ALTER TABLE holistic_state ADD COLUMN review_retry_anchor TEXT NOT NULL DEFAULT ''")
            existing_cols = {row["name"] for row in db.execute("PRAGMA table_info(memories)")}
            for col_name, col_def in MEMORY_MIGRATIONS:
                if col_name not in existing_cols:
                    db.execute(f"ALTER TABLE memories ADD COLUMN {col_name} {col_def}")
            mb_cols = {row["name"] for row in db.execute("PRAGMA table_info(mind_buffer)")}
            if "thread_key" not in mb_cols:
                db.execute("ALTER TABLE mind_buffer ADD COLUMN thread_key TEXT NOT NULL DEFAULT ''")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def rows(self, sql, params=()):
        with self.connect() as db:
            return [dict(row) for row in db.execute(sql, params)]

    def one(self, sql, params=()):
        rows = self.rows(sql, params)
        return rows[0] if rows else None

    def workspace(self, workspace_id):
        result = self.one("SELECT * FROM workspaces WHERE id=?", (workspace_id,))
        if not result:
            raise LookupError("记忆空间不存在。")
        return result

    def now(self, workspace_id):
        days = self.workspace(workspace_id)["clock_days"]
        return (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()

    def create_workspace(self, name, strategy, *, demo_only=False, holistic_mode=None):
        if holistic_mode is None:
            resolved_mode = "candidate_b" if strategy == "holistic" else "standard"
        else:
            mode_str = str(holistic_mode).strip()
            resolved_mode = mode_str if (strategy == "holistic" and mode_str in {"standard", "no_stance", "candidate_a", "candidate_b"}) else "standard"
        item = dict(id=uid(), name=name, strategy=strategy, user_id=uid(), companion_id=uid(), created_at=utcnow())
        with self.connect() as db:
            db.execute("""INSERT INTO workspaces(id,name,strategy,user_id,companion_id,created_at,demo_only,holistic_mode)
                          VALUES(:id,:name,:strategy,:user_id,:companion_id,:created_at,:demo_only,:holistic_mode)""",
                       {**item, "demo_only": int(demo_only), "holistic_mode": resolved_mode})
        return self.workspace(item["id"])

    def create_session(self, workspace_id, title="新的聊天"):
        item = dict(id=uid(), workspace_id=workspace_id, title=title, created_at=self.now(workspace_id))
        with self.connect() as db:
            db.execute("INSERT INTO sessions VALUES(:id,:workspace_id,:title,:created_at)", item)
        return item

    def session(self, workspace_id, session_id):
        result = self.one("SELECT * FROM sessions WHERE workspace_id=? AND id=?", (workspace_id, session_id))
        if not result:
            raise LookupError("聊天不属于当前记忆空间。")
        return result

    def messages(self, workspace_id, session_id, limit=500):
        self.session(workspace_id, session_id)
        return list(reversed(self.rows("SELECT * FROM messages WHERE workspace_id=? AND session_id=? ORDER BY rowid DESC LIMIT ?", (workspace_id,session_id,limit))))

    def context_cutoff(self, workspace_id):
        """普通聊天、时间轴和主动跟进共用同一条边界。旧库兼容原有的操作日志。"""
        row = self.one("""
            SELECT MAX(created_at) AS cutoff FROM memory_changes WHERE workspace_id=? AND
              (action IN ('context_reset','retracted','superseded','deleted') OR
               (action='user_edited' AND (json_extract(after_json,'$.status')='retracted'
                 OR json_type(after_json,'$.content') IS NOT NULL)))
        """, (workspace_id,))
        return row["cutoff"]

    def recent_cross_session_messages(
        self,
        workspace_id: str,
        current_session_id: str,
        now_iso: str,
        cutoff_created_at: str | None = None,
        max_age_hours: float = 24.0,
        limit: int = 6,
        scan_limit: int = 80,
    ) -> list[dict]:
        """拉取同空间其他会话在短期时间窗（默认 24 小时）内、且未被更正/删卡截断的最近对话。"""
        now_dt = datetime.fromisoformat(now_iso)
        fetch_cap = max(limit, scan_limit)
        rows = self.rows(
            "SELECT * FROM messages WHERE workspace_id=? AND session_id!=? ORDER BY rowid DESC LIMIT ?",
            (workspace_id, current_session_id, fetch_cap),
        )
        kept = []
        for row in rows:
            if cutoff_created_at and row["created_at"] <= cutoff_created_at:
                continue
            age_hours = (now_dt - datetime.fromisoformat(row["created_at"])).total_seconds() / 3600.0
            if -0.05 <= age_hours <= max_age_hours:
                kept.append(row)
            if len(kept) >= limit:
                break
        return list(reversed(kept))

    def log(self, db, workspace_id, memory_id, action, reason, before=None, after=None, at=None):
        db.execute("INSERT INTO memory_changes VALUES(?,?,?,?,?,?,?,?)", (uid(),workspace_id,memory_id,action,reason,dumps(before) if before is not None else None,dumps(after) if after is not None else None,at or self.now(workspace_id)))
