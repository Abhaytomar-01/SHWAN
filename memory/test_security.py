
from memory.database import (
    connect_db,
    create_tables,
    save_memory,
    get_memories
)

connection = connect_db()
create_tables(connection)
connection.close()

save_memory(
    "security_test",
    "SHWAN encryption is working"
)

memories = get_memories()

assert any(
    memory[2] == "SHWAN encryption is working"
    for memory in memories
)

connection = connect_db()
cursor = connection.cursor()

cursor.execute("""
    SELECT category, content
    FROM memories
    WHERE category LIKE '%security_test%'
""")

raw_records = cursor.fetchall()

connection.close()

print("Decryption test passed.")

assert not raw_records, "Plaintext was found in the database!"

print("Raw database test passed.")
print("SHWAN memory encryption is working.")
