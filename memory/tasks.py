"""Persistent tasks using SHWAN's existing database and value storage helpers."""
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import re

from memory import database
from memory.database import encrypt_value, decrypt_value
from memory.authorization import (
    request_memory_write_approval, request_memory_maintenance_grant,
    consume_memory_write_grant,
)
from security.audit import record_security_event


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
            due_date TEXT,
            recurrence TEXT,
            next_task_id INTEGER
        )
    """)
    columns = {row[1] for row in connection.execute("PRAGMA table_info(tasks)")}
    if "due_date" not in columns:
        connection.execute("ALTER TABLE tasks ADD COLUMN due_date TEXT")
    if "recurrence" not in columns:
        connection.execute("ALTER TABLE tasks ADD COLUMN recurrence TEXT")
    if "next_task_id" not in columns:
        connection.execute("ALTER TABLE tasks ADD COLUMN next_task_id INTEGER")


def initialize_store():
    """Create or migrate task tables during trusted application startup."""
    request = {"schema_version": 1}
    grant = request_memory_maintenance_grant(
        "initialize_task_schema", request, reason="task_schema_initialization",
    )
    if not consume_memory_write_grant(
        grant, "initialize_task_schema", request,
    ):
        raise PermissionError("A valid task schema authorization is required.")
    with closing(database._connect_db()) as connection:
        connection.execute("BEGIN IMMEDIATE")
        try:
            _ensure_table(connection)
            record_security_event("memory_write_commit_pending", operation="initialize_task_schema",
                                  request_id=grant.request_id, grant_id=grant.grant_id,
                                  decision="pending", source="maintenance")
            connection.commit()
        except Exception:
            connection.rollback()
            record_security_event("memory_write_failed", operation="initialize_task_schema",
                                  request_id=grant.request_id, grant_id=grant.grant_id,
                                  decision="failed", reason_code="schema_exception",
                                  source="maintenance")
            raise
    record_security_event("memory_write", operation="initialize_task_schema",
                          request_id=grant.request_id, grant_id=grant.grant_id,
                          decision="success", result="committed", source="maintenance")


def add_task(text, due_date=None, recurrence=None, *, authorization=None):
    text = text.strip()
    if not text or len(text) > 1000:
        raise ValueError("Task text must contain 1 to 1000 characters.")
    if due_date is not None:
        due_date = date.fromisoformat(due_date).isoformat()
    if recurrence not in (None, "daily", "weekly"):
        raise ValueError("Recurrence must be daily or weekly.")
    if recurrence and not due_date:
        due_date = date.today().isoformat()
    request = dict(text=text, due_date=due_date, recurrence=recurrence)
    if not consume_memory_write_grant(authorization, "add_task", request):
        record_security_event("authorization_denied", operation="add_task",
                              decision="denied", reason_code="missing_or_invalid_grant",
                              source="task_store")
        raise PermissionError("A valid one-use task authorization is required.")
    with closing(database._connect_db()) as connection:
        connection.execute("BEGIN IMMEDIATE")
        now = _now()
        cursor = connection.execute(
            "INSERT INTO tasks (text, status, created_at, updated_at, due_date, recurrence) "
            "VALUES (?, 'pending', ?, ?, ?, ?)",
            (encrypt_value(text), now, now, due_date, recurrence),
        )
        task_id = cursor.lastrowid
        record_security_event("memory_write_commit_pending", operation="add_task",
                              subject_id=task_id, request_id=authorization.request_id,
                              grant_id=authorization.grant_id, decision="pending",
                              source=authorization.source)
        connection.commit()
    record_security_event("memory_write", operation="add_task", subject_id=task_id,
                          request_id=authorization.request_id, grant_id=authorization.grant_id,
                          decision="success", result="committed", source=authorization.source)
    return task_id


def list_tasks(status=None):
    if status not in (None, "pending", "done"):
        raise ValueError("Unknown task status.")
    with closing(database.connect_db()) as connection:
        rows = connection.execute(
            "SELECT id, text, status, created_at, updated_at, completed_at, due_date, recurrence FROM tasks"
            + (" WHERE status = ?" if status else "") + " ORDER BY id",
            (status,) if status else (),
        ).fetchall()
    return [dict(id=r[0], text=decrypt_value(r[1]), status=r[2], created_at=r[3],
                 updated_at=r[4], completed_at=r[5], due_date=r[6], recurrence=r[7]) for r in rows]


def finish_task(task_id, *, authorization=None):
    if not consume_memory_write_grant(authorization, "finish_task", {"task_id": task_id},
                                     resource_id=task_id):
        record_security_event("authorization_denied", operation="finish_task",
                              decision="denied", reason_code="missing_or_invalid_grant",
                              source="task_store")
        raise PermissionError("A valid one-use task authorization is required.")
    with closing(database._connect_db()) as connection:
        connection.execute("BEGIN IMMEDIATE")
        now = _now()
        row = connection.execute(
            "SELECT text, due_date, recurrence, next_task_id FROM tasks WHERE id = ? AND status = 'pending'",
            (task_id,),
        ).fetchone()
        if row is None:
            connection.rollback()
            return False
        cursor = connection.execute(
            "UPDATE tasks SET status = 'done', updated_at = ?, completed_at = ? "
            "WHERE id = ? AND status = 'pending'", (now, now, task_id),
        )
        if cursor.rowcount == 1 and row[2] in ("daily", "weekly") and row[3] is None:
            interval = timedelta(days=1 if row[2] == "daily" else 7)
            next_due = date.fromisoformat(row[1]) if row[1] else date.today()
            next_due += interval
            while next_due < date.today():
                next_due += interval
            next_task = connection.execute(
                "INSERT INTO tasks (text, status, created_at, updated_at, due_date, recurrence) "
                "VALUES (?, 'pending', ?, ?, ?, ?)",
                (row[0], now, now, next_due.isoformat(), row[2]),
            )
            connection.execute("UPDATE tasks SET next_task_id = ? WHERE id = ?",
                               (next_task.lastrowid, task_id))
        updated = cursor.rowcount == 1
        if updated:
            record_security_event("memory_write_commit_pending", operation="finish_task",
                                  subject_id=task_id, request_id=authorization.request_id,
                                  grant_id=authorization.grant_id, decision="pending",
                                  source=authorization.source)
            connection.commit()
        else:
            connection.rollback()
    if updated:
        record_security_event("memory_write", operation="finish_task", subject_id=task_id,
                              request_id=authorization.request_id,
                              grant_id=authorization.grant_id, decision="success",
                              result="committed", source=authorization.source)
    return updated


def reopen_task(task_id, *, authorization=None):
    if not consume_memory_write_grant(authorization, "reopen_task", {"task_id": task_id},
                                     resource_id=task_id):
        record_security_event("authorization_denied", operation="reopen_task",
                              decision="denied", reason_code="missing_or_invalid_grant",
                              source="task_store")
        raise PermissionError("A valid one-use task authorization is required.")
    with closing(database._connect_db()) as connection:
        connection.execute("BEGIN IMMEDIATE")
        cursor = connection.execute(
            "UPDATE tasks SET status = 'pending', updated_at = ?, completed_at = NULL "
            "WHERE id = ? AND status = 'done'", (_now(), task_id),
        )
        updated = cursor.rowcount == 1
        if updated:
            record_security_event("memory_write_commit_pending", operation="reopen_task",
                                  subject_id=task_id, request_id=authorization.request_id,
                                  grant_id=authorization.grant_id, decision="pending",
                                  source=authorization.source)
            connection.commit()
        else:
            connection.rollback()
    if updated:
        record_security_event("memory_write", operation="reopen_task", subject_id=task_id,
                              request_id=authorization.request_id,
                              grant_id=authorization.grant_id, decision="success",
                              result="committed", source=authorization.source)
    return updated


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


def split_recurrence(text):
    match = re.search(r"\s+(?:every (day|week)|daily|weekly)\s*[.!]?$", text, re.I)
    if not match:
        return text, None
    value = match.group(0).strip().rstrip(".!").casefold()
    return text[:match.start()].strip(), "daily" if value in ("every day", "daily") else "weekly"


def parse_command(message):
    text = message.strip().replace("’", "'")
    if re.fullmatch(r"(?:what(?:'s| is) (?:coming up|due (?:this|next) week)|"
                    r"list upcoming tasks|show upcoming tasks)[?.!\s]*", text, re.I):
        q = text.casefold()
        return "upcoming", "next" if "next week" in q else "week" if "this week" in q else "rolling"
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
            detail, recurrence = split_recurrence(detail)
            text, due = split_due_date(detail)
            normalized_due = date.fromisoformat(due).isoformat() if due else None
            normalized_recurrence = recurrence
            if normalized_recurrence and not normalized_due:
                normalized_due = date.today().isoformat()
            request = dict(text=text, due_date=normalized_due,
                           recurrence=normalized_recurrence)
            grant = request_memory_write_approval(
                "add_task", request, f"Add this task: {text}",
                spoken_prompt=f"Should I add this task: {text}?",
                source="task_request",
            )
            if grant is None:
                return "Task not added."
            task_id = add_task(text, due, recurrence, authorization=grant)
        except ValueError:
            return "Please give the due date as today, tomorrow, or a valid YYYY-MM-DD."
        suffix = ", ".join(part for part in (f"due {due}" if due else "", recurrence or "") if part)
        return f"Added task {task_id}: {text}" + (f" ({suffix})." if suffix else ".")
    if action == "reopen":
        task_id = int(detail)
        grant = request_memory_write_approval(
            "reopen_task", {"task_id": task_id}, f"Reopen task {task_id}?",
            resource_id=task_id, source="task_request",
        )
        if grant is None:
            return "Task reopen cancelled."
        return (f"Reopened task {detail}." if reopen_task(task_id, authorization=grant)
                else "That task was not found among completed tasks.")
    pending = list_tasks("pending")
    if action == "upcoming":
        today = date.today()
        start = today + timedelta(days=7 - today.weekday()) if detail == "next" else today
        end = (start + timedelta(days=6 - start.weekday()) if detail in ("next", "week")
               else today + timedelta(days=6))
        matches = sorted((t for t in pending if t["due_date"] and
                          start.isoformat() <= t["due_date"] <= end.isoformat()),
                         key=lambda t: (t["due_date"], t["id"]))
        return ("No tasks are due in that period." if not matches else "Upcoming tasks: " +
                "; ".join(f"{t['id']}. {t['text']} (due {t['due_date']})" for t in matches) + ".")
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
    grant = request_memory_write_approval(
        "finish_task", {"task_id": task["id"]}, f"Mark task {task['id']} as done?",
        resource_id=task["id"], source="task_request",
    )
    if grant is None:
        return "Task completion cancelled."
    return (f"Marked task {task['id']} as done." if finish_task(task["id"], authorization=grant)
            else "That task is no longer pending.")
