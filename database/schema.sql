CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_name TEXT,
    subject TEXT,
    answer_key_filename TEXT,
    student_sheet_filename TEXT,
    evaluation_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS evaluation_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    evaluation_id INTEGER NOT NULL,
    question_number TEXT NOT NULL,
    accuracy REAL NOT NULL,
    semantic_similarity REAL,
    teacher_marks REAL,
    max_marks REAL,
    ai_suggested_marks REAL,
    marks_difference REAL,
    decision TEXT,

    rag_similarity REAL,
    retrieved_context TEXT,
    rag_feedback TEXT,

    mlp_marks REAL,
    lightgbm_marks REAL,
    rag_marks REAL,
    selected_model TEXT,
    ml_suggested_marks REAL,
    model_prediction REAL,
    ml_raw_marks REAL,
    ml_error TEXT,
    marks_source TEXT,

    FOREIGN KEY (evaluation_id)
        REFERENCES evaluations(id)
        ON DELETE CASCADE
);