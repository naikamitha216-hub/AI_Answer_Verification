import sqlite3

DB_PATH = "database/answer_verification.db"

connection = sqlite3.connect(DB_PATH)
cursor = connection.cursor()

columns = {
    "rag_similarity": "REAL",
    "retrieved_context": "TEXT",
    "rag_feedback": "TEXT"
}

existing_columns = [
    row[1]
    for row in cursor.execute(
        "PRAGMA table_info(evaluation_results)"
    ).fetchall()
]

for column_name, column_type in columns.items():

    if column_name not in existing_columns:

        cursor.execute(
            f"ALTER TABLE evaluation_results "
            f"ADD COLUMN {column_name} {column_type}"
        )

        print(f"Added column: {column_name}")

    else:
        print(f"Already exists: {column_name}")

connection.commit()
connection.close()

print("RAG database migration completed!")