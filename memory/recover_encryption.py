
import sqlite3
import keyring

from pathlib import Path
from cryptography.fernet import Fernet, InvalidToken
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


def create_backup():

    if BACKUP_PATH.exists():
        raise FileExistsError(
            f"Backup already exists: {BACKUP_PATH}\n"
            "Do not overwrite it. Rename it or choose another backup name."
        )

    source = sqlite3.connect(DATABASE_PATH)

    try:
        backup = sqlite3.connect(BACKUP_PATH)

        try:
            source.backup(backup)

            result = backup.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0]

            if result != "ok":
                raise RuntimeError(
                    f"Backup integrity check failed: {result}"
                )

        finally:
            backup.close()

    finally:
        source.close()

    print(f"Backup created and verified: {BACKUP_PATH}")


def recover_database():

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(DATABASE_PATH)

    cipher = get_existing_cipher()
    record_security_event("maintenance_started", operation="encryption_recovery",
                          decision="started", source="explicit_local_command")

    # Create a verified backup before modifying anything.
    create_backup()

    connection = sqlite3.connect(DATABASE_PATH)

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

        connection.commit()

        record_security_event("maintenance_completed", operation="encryption_recovery",
                              decision="success", source="explicit_local_command")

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
                              decision="failed", reason_code="recovery_exception",
                              source="explicit_local_command")
        raise

    finally:
        connection.close()


if __name__ == "__main__":

    try:
        recover_database()

    except Exception as error:
        print(f"\nRECOVERY STOPPED: {error}")
        print("Check your backup before attempting another recovery.")
