
import sqlite3
import keyring
import os
import stat

from pathlib import Path
from cryptography.fernet import Fernet, InvalidToken
from memory.authorization import request_memory_write_approval, consume_memory_write_grant
from memory.database import connect_db_readonly
from security.audit import record_security_event


DATABASE_PATH = Path(__file__).resolve().parent / "memory.db"
BACKUP_PATH = Path(__file__).resolve().parent / "memory_before_recovery.db"

KEYCHAIN_SERVICE = "SHWAN"
KEYCHAIN_ACCOUNT = "memory-encryption-key"

MAX_LAYERS = 20


def get_existing_cipher():
    """Load the existing key without generating a replacement."""

    key = keyring.get_password(
        KEYCHAIN_SERVICE,
        KEYCHAIN_ACCOUNT
    )

    if key is None:
        raise RuntimeError(
            "Encryption key not found in macOS Keychain. "
            "Recovery stopped to protect your data."
        )

    return Fernet(key.encode("utf-8"))


def decrypt_all_layers(value, cipher):
    """Decrypt repeatedly until the original plaintext is reached."""

    if value is None:
        return None, 0

    layers = 0

    while isinstance(value, str) and value.startswith("gAAAA"):

        if layers >= MAX_LAYERS:
            raise RuntimeError(
                "Maximum encryption depth exceeded."
            )

        try:
            value = cipher.decrypt(
                value.encode("utf-8")
            ).decode("utf-8")

        except InvalidToken as error:
            raise RuntimeError(
                "Decryption failed. No database changes committed."
            ) from error

        layers += 1

    return value, layers


def _open_secure_db(path: Path) -> sqlite3.Connection:
    parent = path.parent
    if parent.is_symlink():
        raise RuntimeError("Database parent directory must not be a symlink.")
    if path.is_symlink():
        raise RuntimeError("Database path must not be a symlink.")
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            raise RuntimeError("Database path is not a regular file.")
        os.fchmod(descriptor, 0o600)
        expected_inode = (file_stat.st_dev, file_stat.st_ino)
    finally:
        os.close(descriptor)
    connection = sqlite3.connect(path)
    try:
        after_stat = os.lstat(path)
        if (
            stat.S_ISLNK(after_stat.st_mode)
            or not stat.S_ISREG(after_stat.st_mode)
            or (after_stat.st_dev, after_stat.st_ino) != expected_inode
        ):
            raise RuntimeError("Database path changed during open.")
    except Exception:
        connection.close()
        raise
    return connection


def _create_backup():

    if BACKUP_PATH.parent.is_symlink():
        raise RuntimeError("Backup parent directory must not be a symlink.")
    if BACKUP_PATH.exists() or BACKUP_PATH.is_symlink():
        raise FileExistsError(
            f"Backup already exists: {BACKUP_PATH}\n"
            "Do not overwrite it. Rename it or choose another backup name."
        )

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(BACKUP_PATH, flags, 0o600)
    created_backup = True
    try:
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise RuntimeError("Backup path is not a regular file.")
            os.fchmod(descriptor, 0o600)
        finally:
            os.close(descriptor)

        source = connect_db_readonly(DATABASE_PATH)
        try:
            backup = _open_secure_db(BACKUP_PATH)
            try:
                source.backup(backup)
                result = backup.execute("PRAGMA integrity_check").fetchone()[0]
                if result != "ok":
                    raise RuntimeError(
                        f"Backup integrity check failed: {result}"
                    )
            finally:
                backup.close()
        finally:
            source.close()
    except Exception:
        if created_backup:
            try:
                BACKUP_PATH.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    print(f"Backup created and verified: {BACKUP_PATH}")


def recover_database(*, authorization=None):

    request = {"operation": "re_encrypt_memory_fields", "database": "primary"}
    if not consume_memory_write_grant(authorization, "encryption_recovery", request):
        record_security_event("authorization_denied", operation="encryption_recovery",
                              decision="denied", reason_code="missing_or_invalid_grant",
                              source="encryption_recovery")
        raise PermissionError("A one-use authorization is required for encryption recovery.")

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(DATABASE_PATH)

    cipher = get_existing_cipher()
    record_security_event("maintenance_started", operation="encryption_recovery",
                          request_id=authorization.request_id,
                          grant_id=authorization.grant_id, decision="started",
                          source=authorization.source)

    # Create a verified backup before modifying anything.
    _create_backup()

    connection = _open_secure_db(DATABASE_PATH)

    try:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT id, category, content, embedding
            FROM memories
            ORDER BY id
        """)

        records = cursor.fetchall()

        recovered = []

        for memory_id, category, content, embedding in records:

            plain_category, category_layers = decrypt_all_layers(
                category, cipher
            )

            plain_content, content_layers = decrypt_all_layers(
                content, cipher
            )

            plain_embedding, embedding_layers = decrypt_all_layers(
                embedding, cipher
            )

            recovered.append((
                memory_id,
                plain_category,
                plain_content,
                plain_embedding,
                category_layers,
                content_layers,
                embedding_layers
            ))

        # All records have decrypted successfully before updates begin.
        connection.execute("BEGIN IMMEDIATE")

        for (
            memory_id,
            category,
            content,
            embedding,
            category_layers,
            content_layers,
            embedding_layers
        ) in recovered:

            encrypted_category = cipher.encrypt(
                category.encode("utf-8")
            ).decode("utf-8")

            encrypted_content = cipher.encrypt(
                content.encode("utf-8")
            ).decode("utf-8")

            encrypted_embedding = (
                cipher.encrypt(
                    embedding.encode("utf-8")
                ).decode("utf-8")
                if embedding is not None
                else None
            )

            # Verify every newly encrypted field before writing.
            assert cipher.decrypt(
                encrypted_category.encode("utf-8")
            ).decode("utf-8") == category

            assert cipher.decrypt(
                encrypted_content.encode("utf-8")
            ).decode("utf-8") == content

            if embedding is not None:
                assert cipher.decrypt(
                    encrypted_embedding.encode("utf-8")
                ).decode("utf-8") == embedding

            cursor.execute("""
                UPDATE memories
                SET category = ?,
                    content = ?,
                    embedding = ?
                WHERE id = ?
            """, (
                encrypted_category,
                encrypted_content,
                encrypted_embedding,
                memory_id
            ))

        record_security_event("memory_write_commit_pending", operation="encryption_recovery",
                              request_id=authorization.request_id,
                              grant_id=authorization.grant_id, decision="pending",
                              source=authorization.source)
        connection.commit()

        record_security_event("maintenance_completed", operation="encryption_recovery",
                              request_id=authorization.request_id,
                              grant_id=authorization.grant_id, decision="success",
                              source=authorization.source)

        print("\nRecovery completed successfully.")
        print(f"Records recovered: {len(recovered)}")

        for record in recovered:
            memory_id = record[0]
            content_layers = record[5]

            print(
                f"Memory {memory_id}: "
                f"{content_layers} content encryption layers recovered"
            )

        print("\nYour original backup remains untouched.")

    except Exception:
        connection.rollback()
        record_security_event("maintenance_failed", operation="encryption_recovery",
                              request_id=authorization.request_id,
                              grant_id=authorization.grant_id,
                              decision="failed", reason_code="recovery_exception",
                              source=authorization.source)
        raise

    finally:
        connection.close()


if __name__ == "__main__":

    try:
        request = {"operation": "re_encrypt_memory_fields", "database": "primary"}
        authorization = request_memory_write_approval(
            "encryption_recovery", request,
            "Run memory encryption recovery? This creates a private local backup, then rewrites encrypted fields using the existing Keychain key.",
            strong=True, source="explicit_local_command",
        )
        if authorization is None:
            print("Encryption recovery cancelled.")
        else:
            recover_database(authorization=authorization)

    except Exception as error:
        print(f"\nRECOVERY STOPPED: {error}")
        print("Check your backup before attempting another recovery.")
