"""Filesystem and descriptor security guards for local SQLite databases.

macOS /dev/fd semantics (verified empirically on SQLite 3.55 / Python 3.12):
- Read-only descriptor URIs (``file:/dev/fd/<fd>?mode=ro``) work safely and
  prevent post-verification path replacement from redirecting reads.
- Writable descriptor URIs fail on macOS because SQLite requires writable
  sidecar files (-journal/-wal/-shm) in the database directory.

Therefore writable opens enforce:
1. Trusted, non-symlink parent directory (owned by current euid or root,
   not group/world writable without the sticky bit).
2. Non-symlink target and existing sidecar files (-journal/-wal/-shm).
3. ``O_NOFOLLOW`` open followed by ``fstat`` checks: regular file,
   ``st_nlink == 1``, owner check, and ``0o600`` mode enforcement.
4. Immediate post-open ``lstat`` verification matching ``(st_dev, st_ino)``,
   regular-file type, and ``st_nlink == 1``.

Residual threat model (honest limitation):
Under Python's standard ``sqlite3`` API on macOS, a concurrent attacker running
with write access to the database parent directory (including a malicious
process under the same macOS user account) can theoretically race the window
between closing the verified descriptor and SQLite's path-based open.
"""

import os
from pathlib import Path
import sqlite3
import stat
import threading


SIDECAR_SUFFIXES = ("-journal", "-wal", "-shm")


class DescriptorReadOnlyConnection(sqlite3.Connection):
    """sqlite3.Connection bound to an already-verified read-only fd."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._verified_fd = None
        self._fd_lock = threading.Lock()

    def _attach_verified_fd(self, fd: int) -> None:
        self._verified_fd = fd

    def _release_verified_fd(self) -> None:
        with self._fd_lock:
            fd = self._verified_fd
            self._verified_fd = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._release_verified_fd()

    def __del__(self):
        self._release_verified_fd()


def verify_directory_trust(parent: Path, *, label: str = "Database") -> None:
    """Fail closed if ``parent`` is symlinked, non-directory, or untrusted."""
    if parent.is_symlink():
        raise RuntimeError(f"{label} parent directory must not be a symlink.")
    try:
        dir_stat = os.lstat(parent)
    except FileNotFoundError:
        raise
    if stat.S_ISLNK(dir_stat.st_mode) or not stat.S_ISDIR(dir_stat.st_mode):
        raise RuntimeError(f"{label} parent path is not a safe directory.")
    euid = os.geteuid()
    if dir_stat.st_uid not in (euid, 0):
        raise RuntimeError(f"{label} parent directory is owned by an untrusted user.")
    mode = stat.S_IMODE(dir_stat.st_mode)
    # Reject group/world writable directories unless sticky bit is set.
    if (mode & 0o022) and not (mode & stat.S_ISVTX):
        raise RuntimeError(
            f"{label} parent directory permissions ({oct(mode)}) are unsafe."
        )


def verify_sidecar_paths(db_path: Path, *, label: str = "Database") -> None:
    """Reject symlinked, non-regular, hardlinked, or untrusted SQLite sidecars."""
    euid = os.geteuid()
    for suffix in SIDECAR_SUFFIXES:
        sidecar = Path(f"{db_path}{suffix}")
        try:
            st = os.lstat(sidecar)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode):
            raise RuntimeError(f"{label} sidecar file must not be a symlink: {suffix}.")
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"{label} sidecar path is not a regular file: {suffix}.")
        if st.st_nlink > 1:
            raise RuntimeError(f"{label} sidecar file has multiple hard links: {suffix}.")
        if st.st_uid not in (euid, 0):
            raise RuntimeError(f"{label} sidecar file is owned by an untrusted user: {suffix}.")


def _verify_regular_fd(descriptor: int, *, label: str = "Database") -> tuple[int, int]:
    file_stat = os.fstat(descriptor)
    if not stat.S_ISREG(file_stat.st_mode):
        raise RuntimeError(f"{label} path is not a regular file.")
    if file_stat.st_nlink > 1:
        raise RuntimeError(f"{label} path must not have multiple hard links.")
    euid = os.geteuid()
    if euid != 0 and file_stat.st_uid != euid:
        raise RuntimeError(f"{label} file is owned by an untrusted user.")
    return (file_stat.st_dev, file_stat.st_ino)


def verify_safe_db_path(
    db_path: Path,
    *,
    allow_create: bool = False,
    label: str = "Database",
) -> Path:
    verify_directory_trust(db_path.parent, label=label)
    if db_path.is_symlink():
        raise RuntimeError(f"{label} path must not be a symlink.")
    if not allow_create and not db_path.exists():
        raise FileNotFoundError(db_path)
    verify_sidecar_paths(db_path, label=label)
    return db_path


def open_readonly_sqlite(
    db_path: str | Path,
    *,
    label: str = "Database",
    os_open=None,
    sqlite_connect=None,
) -> DescriptorReadOnlyConnection:
    """Open ``db_path`` read-only via a verified ``/dev/fd`` descriptor."""
    path = verify_safe_db_path(Path(db_path), allow_create=False, label=label)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    opener = os_open or os.open
    connector = sqlite_connect or sqlite3.connect
    descriptor = opener(path, flags)
    try:
        _verify_regular_fd(descriptor, label=label)
        connection = connector(
            f"file:/dev/fd/{descriptor}?mode=ro",
            uri=True,
            factory=DescriptorReadOnlyConnection,
        )
    except Exception:
        os.close(descriptor)
        raise
    connection._attach_verified_fd(descriptor)
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


def open_writable_sqlite(
    db_path: str | Path,
    *,
    allow_create: bool = True,
    enforce_mode: int = 0o600,
    label: str = "Database",
    os_open=None,
    sqlite_connect=None,
) -> sqlite3.Connection:
    """Open a writable SQLite DB with strict directory, sidecar, and inode checks.

    See module docstring for the honest macOS residual TOCTOU threat model.
    """
    path = verify_safe_db_path(Path(db_path), allow_create=allow_create, label=label)
    flags = os.O_RDWR | (os.O_CREAT if allow_create else 0) | getattr(os, "O_NOFOLLOW", 0)
    opener = os_open or os.open
    descriptor = opener(path, flags, enforce_mode)
    try:
        expected_inode = _verify_regular_fd(descriptor, label=label)
        os.fchmod(descriptor, enforce_mode)
    finally:
        os.close(descriptor)

    verify_sidecar_paths(path, label=label)
    connector = sqlite_connect or sqlite3.connect
    connection = connector(path)
    try:
        after_stat = os.lstat(path)
        if (
            stat.S_ISLNK(after_stat.st_mode)
            or not stat.S_ISREG(after_stat.st_mode)
            or after_stat.st_nlink > 1
            or (after_stat.st_dev, after_stat.st_ino) != expected_inode
        ):
            raise RuntimeError(f"{label} path was replaced during open.")
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA foreign_keys = ON")
    except Exception:
        connection.close()
        raise
    return connection


def open_exclusive_backup_file(backup_path: Path, *, mode: int = 0o600) -> None:
    """Atomically create a brand-new, private backup placeholder without overwriting."""
    verify_directory_trust(backup_path.parent, label="Backup")
    if backup_path.exists() or backup_path.is_symlink():
        raise FileExistsError(
            f"Backup already exists: {backup_path}\n"
            "Do not overwrite it. Rename it or choose another backup name."
        )
    verify_sidecar_paths(backup_path, label="Backup")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(backup_path, flags, mode)
    try:
        try:
            _verify_regular_fd(descriptor, label="Backup")
            os.fchmod(descriptor, mode)
        finally:
            os.close(descriptor)
    except Exception:
        try:
            backup_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
