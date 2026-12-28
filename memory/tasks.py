"""Persistent tasks using SHWAN's existing database and value storage helpers."""
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import re

from memory.database import connect_db, encrypt_value, decrypt_value


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _ensure_table(connection):
    connection.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('pending', 'done')),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            completed_at TEXT,
            due_date TEXT
        )
    """)
    columns = {row[1] for row in connection.execute("PRAGMA table_info(tasks)")}
    if "due_date" not in columns:
        connection.execute("ALTER TABLE tasks ADD COLUMN due_date TEXT")


def add_task(text, due_date=None):
    text = text.strip()
    if not text or len(text) > 1000:
        raise ValueError("Task text must contain 1 to 1000 characters.")
    if due_date is not None:
        due_date = date.fromisoformat(due_date).isoformat()
    with closing(connect_db()) as connection, connection:
        _ensure_table(connection)
        now = _now()
        cursor = connection.execute(
            "INSERT INTO tasks (text, status, created_at, updated_at, due_date) VALUES (?, 'pending', ?, ?, ?)",
            (encrypt_value(text), now, now, due_date),
        )
        return cursor.lastrowid


def list_tasks(status=None):
    if status not in (None, "pending", "done"):
        raise ValueError("Unknown task status.")
    with closing(connect_db()) as connection, connection:
        _ensure_table(connection)
        rows = connection.execute(
            "SELECT id, text, status, created_at, updated_at, completed_at, due_date FROM tasks"
            + (" WHERE status = ?" if status else "") + " ORDER BY id",
            (status,) if status else (),
        ).fetchall()
    return [dict(id=r[0], text=decrypt_value(r[1]), status=r[2], created_at=r[3],
                 updated_at=r[4], completed_at=r[5], due_date=r[6]) for r in rows]


def finish_task(task_id):
    with closing(connect_db()) as connection, connection:
        _ensure_table(connection)
        now = _now()
        cursor = connection.execute(
            "UPDATE tasks SET status = 'done', updated_at = ?, completed_at = ? "
            "WHERE id = ? AND status = 'pending'", (now, now, task_id),
        )
        return cursor.rowcount == 1


def reopen_task(task_id):
    with closing(connect_db()) as connection, connection:
        _ensure_table(connection)
        cursor = connection.execute(
            "UPDATE tasks SET status = 'pending', updated_at = ?, completed_at = NULL "
            "WHERE id = ? AND status = 'done'", (_now(), task_id),
        )
        return cursor.rowcount == 1


def split_due_date(text, today=None):
    """Extract an explicitly stated due date from the end of a task."""
    today = today or date.today()
    match = re.search(r"\s+due\s+(?:on\s+)?(today|tomorrow|\d{4}-\d{2}-\d{2})\s*[.!]?$",
                      text, re.I)
    if not match:
        return text.strip().rstrip("."), None
    value = match.group(1).casefold()
    due = (today if value == "today" else today + timedelta(days=1)
           if value == "tomorrow" else date.fromisoformat(value))
    return text[:match.start()].strip(), due.isoformat()


def parse_command(message):
    text = message.strip().replace("’", "'")
    reopen = re.fullmatch(r"(?:reopen|restore)\s+task\s+(\d+)[.!]?", text, re.I)
    if reopen:
        return "reopen", reopen.group(1)
    if re.fullmatch(r"(?:what(?:'s| is) (?:due today|overdue)|list (?:overdue|today's) tasks)[?.!\s]*",
                    text, re.I):
        return ("overdue" if "overdue" in text.casefold() else "today"), ""
    if re.match(r"i (?:finished|completed|have finished|have completed) (?:learning|studying)\b", text, re.I):
        return None
    add = re.fullmatch(r"(?:please\s+)?add (?:a |the )?task(?: to)?\s*[:,-]?\s+(.+)", text, re.I | re.S)
    if add:
        return "add", add.group(1).strip().rstrip(".")
    if re.fullmatch(r"(?:what(?:'s| is) left|what (?:are|is) (?:my |the )?(?:pending )?tasks|"
                    r"list (?:my |the )?tasks|show (?:my |the )?(?:pending )?tasks)[?.!\s]*", text, re.I):
        return "list", ""
    done = re.fullmatch(r"(?:i (?:finished|completed|have finished|have completed)|"
                        r"mark (?:task )?)\s*(.+?)(?:\s+as done)?[.!]?\s*", text, re.I)
    if done:
        return "finish", done.group(1).strip()
    return None


def handle_command(message):
    command = parse_command(message)
    if not command:
        return None
    action, detail = command
    if action == "add":
        try:
            text, due = split_due_date(detail)
            task_id = add_task(text, due)
        except ValueError:
            return "Please give the due date as today, tomorrow, or a valid YYYY-MM-DD."
        return f"Added task {task_id}: {text}" + (f" (due {due})." if due else ".")
    if action == "reopen":
        return (f"Reopened task {detail}." if reopen_task(int(detail))
                else "That task was not found among completed tasks.")
    pending = list_tasks("pending")
    if action in ("today", "overdue"):
        today = date.today().isoformat()
        pending = [t for t in pending if t["due_date"] and
                   (t["due_date"] == today if action == "today" else t["due_date"] < today)]
        if not pending:
            return "No tasks are due today." if action == "today" else "You have no overdue tasks."
        return ("Tasks due today: " if action == "today" else "Overdue tasks: ") + "; ".join(
            f"{t['id']}. {t['text']} (due {t['due_date']})" for t in pending
        ) + "."
    if action == "list":
        if not pending:
            return "You have no pending tasks."
        return "Your pending tasks are " + "; ".join(
            f"{t['id']}. {t['text']}" + (f" (due {t['due_date']})" if t["due_date"] else "")
            for t in pending
        ) + "."
    needle = re.sub(r"^task\s*", "", detail, flags=re.I).strip().casefold()
    if needle.isdigit():
        matches = [t for t in pending if t["id"] == int(needle)]
    else:
        exact = [t for t in pending if t["text"].casefold() == needle]
        matches = exact or [t for t in pending if needle and needle in t["text"].casefold()]
    if len(matches) != 1:
        return ("I couldn't find that pending task." if not matches else
                "Which task number do you mean? Say 'I finished task " +
                "' followed by the number. Matches are " + ", ".join(str(t["id"]) for t in matches))
    task = matches[0]
    return (f"Marked task {task['id']} as done." if finish_task(task["id"])
            else "That task is no longer pending.")
