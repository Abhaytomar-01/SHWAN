"""First-time setup: python -m memory.setup_key"""
import sqlite3

import keyring
from cryptography.fernet import Fernet

from memory import database


def has_saved_memories():
    if not database.DATABASE_PATH.exists():
        return False
    connection = sqlite3.connect(database.DATABASE_PATH)
    try:
        return connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0] > 0
    except sqlite3.OperationalError:
        return False
    finally:
        connection.close()


def main():
    if keyring.get_password(database.KEYCHAIN_SERVICE, database.KEYCHAIN_ACCOUNT):
        print("An encryption key already exists. Nothing changed.")
    elif has_saved_memories():
        print("Memories exist but the key is missing. Restore the old key; a new one cannot read them.")
    else:
        keyring.set_password(database.KEYCHAIN_SERVICE, database.KEYCHAIN_ACCOUNT,
                             Fernet.generate_key().decode())
        print("Encryption key created in your Keychain.")


if __name__ == "__main__":
    main()
