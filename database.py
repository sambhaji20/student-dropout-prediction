import sqlite3
import json
import os
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
from flask import g

DATABASE = os.path.join('instance', 'studentguard.db')


def get_db():
    """Get or create a database connection for the current request context."""
    if 'db' not in g:
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def close_db(e=None):
    """Close the database connection at the end of the request."""
    db = g.pop('db', None)
    if db is not None:
        db.close()


def init_db(app):
    """Initialize the database: create tables, default admin, register teardown."""
    os.makedirs(os.path.dirname(DATABASE) if os.path.dirname(DATABASE) else '.', exist_ok=True)

    with app.app_context():
        db = get_db()

        # Create all tables
        db.executescript('''
            CREATE TABLE IF NOT EXISTS admin (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                gender TEXT DEFAULT 'Other',
                dob TEXT DEFAULT '',
                department TEXT DEFAULT '',
                course TEXT DEFAULT '',
                admission_year INTEGER,
                semester INTEGER DEFAULT 1,
                email TEXT DEFAULT '',
                phone TEXT DEFAULT '',
                status TEXT DEFAULT 'Active',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS academic_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER REFERENCES students(id) ON DELETE CASCADE,
                semester INTEGER,
                attendance REAL DEFAULT 0.0,
                marks REAL DEFAULT 0.0,
                credits_enrolled REAL DEFAULT 0.0,
                credits_completed REAL DEFAULT 0.0,
                backlogs INTEGER DEFAULT 0,
                subjects TEXT DEFAULT '',
                fee_status TEXT DEFAULT 'Paid',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT,
                predicted_class TEXT,
                dropout_prob REAL,
                non_dropout_prob REAL,
                risk_level TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS model_info (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                algorithm TEXT,
                accuracy REAL,
                precision_score REAL,
                recall REAL,
                f1 REAL,
                roc_auc REAL,
                features_used TEXT,
                model_path TEXT,
                confusion_matrix TEXT DEFAULT '',
                trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS dataset_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                total_records INTEGER DEFAULT 0,
                unique_students INTEGER DEFAULT 0,
                dropout_count INTEGER DEFAULT 0,
                non_dropout_count INTEGER DEFAULT 0,
                departments TEXT DEFAULT '[]',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        ''')

        db.commit()

        # Migrate existing model_info table if confusion_matrix column is missing
        cols = [row[1] for row in db.execute("PRAGMA table_info(model_info)").fetchall()]
        if 'confusion_matrix' not in cols:
            db.execute("ALTER TABLE model_info ADD COLUMN confusion_matrix TEXT DEFAULT ''")
            db.commit()

        create_default_admin()
        close_db()

    app.teardown_appcontext(close_db)


def create_default_admin():
    """Create the default admin user if not already present."""
    db = get_db()
    existing = db.execute("SELECT id FROM admin WHERE username = ?", ('admin',)).fetchone()
    if not existing:
        db.execute(
            "INSERT INTO admin (username, password_hash) VALUES (?, ?)",
            ('admin', generate_password_hash('admin123'))
        )
        db.commit()


# ─── Admin ────────────────────────────────────────────────

def get_admin(username):
    """Retrieve an admin user by username."""
    db = get_db()
    row = db.execute("SELECT * FROM admin WHERE username = ?", (username,)).fetchone()
    return dict(row) if row else None


# ─── Students CRUD ────────────────────────────────────────

def add_student(data):
    """Add a new student. Returns the new row id."""
    db = get_db()
    cursor = db.execute(
        """INSERT INTO students
           (student_id, name, gender, dob, department, course,
            admission_year, semester, email, phone, status)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            data['student_id'], data['name'], data.get('gender', 'Other'),
            data.get('dob', ''), data.get('department', ''),
            data.get('course', ''), data.get('admission_year', datetime.now().year),
            data.get('semester', 1), data.get('email', ''),
            data.get('phone', ''), data.get('status', 'Active'),
        )
    )
    db.commit()
    return cursor.lastrowid


def get_all_students(search=None, department=None, year=None):
    """Retrieve students with optional filtering."""
    db = get_db()
    query = "SELECT * FROM students WHERE 1=1"
    params = []

    if search:
        query += " AND (student_id LIKE ? OR name LIKE ? OR email LIKE ?)"
        like = f"%{search}%"
        params.extend([like, like, like])
    if department:
        query += " AND department = ?"
        params.append(department)
    if year is not None:
        query += " AND admission_year = ?"
        params.append(year)

    query += " ORDER BY created_at DESC"
    rows = db.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_student(student_id):
    """Retrieve a single student by internal id."""
    db = get_db()
    row = db.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
    return dict(row) if row else None


def update_student(student_id, data):
    """Update a student record. Returns True on success."""
    db = get_db()
    db.execute(
        """UPDATE students SET
            name=?, gender=?, dob=?, department=?, course=?,
            admission_year=?, semester=?, email=?, phone=?, status=?
           WHERE id=?""",
        (
            data.get('name', ''), data.get('gender', 'Other'),
            data.get('dob', ''), data.get('department', ''),
            data.get('course', ''), data.get('admission_year'),
            data.get('semester'), data.get('email', ''),
            data.get('phone', ''), data.get('status', 'Active'),
            student_id,
        )
    )
    db.commit()
    return True


def delete_student(student_id):
    """Delete a student and cascade to related records."""
    db = get_db()
    db.execute("DELETE FROM academic_records WHERE student_id = ?", (student_id,))
    db.execute("DELETE FROM students WHERE id = ?", (student_id,))
    db.commit()
    return True


# ─── Academic Records ────────────────────────────────────

def add_academic_record(student_id, data):
    """Add an academic record for a student. Returns new row id."""
    db = get_db()
    cursor = db.execute(
        """INSERT INTO academic_records
           (student_id, semester, attendance, marks, credits_enrolled,
            credits_completed, backlogs, subjects, fee_status)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            student_id, data.get('semester', 1),
            data.get('attendance', 0.0), data.get('marks', 0.0),
            data.get('credits_enrolled', 0.0), data.get('credits_completed', 0.0),
            data.get('backlogs', 0), data.get('subjects', ''),
            data.get('fee_status', 'Paid'),
        )
    )
    db.commit()
    return cursor.lastrowid


def get_academic_records(student_id):
    """Retrieve all academic records for a student (by internal id)."""
    db = get_db()
    rows = db.execute(
        "SELECT * FROM academic_records WHERE student_id = ? ORDER BY semester ASC",
        (student_id,)
    ).fetchall()
    return [dict(r) for r in rows]


def update_academic_record(record_id, data):
    """Update an academic record."""
    db = get_db()
    db.execute(
        """UPDATE academic_records SET
            semester=?, attendance=?, marks=?, credits_enrolled=?,
            credits_completed=?, backlogs=?, subjects=?, fee_status=?
           WHERE id=?""",
        (
            data.get('semester'), data.get('attendance'),
            data.get('marks'), data.get('credits_enrolled'),
            data.get('credits_completed'), data.get('backlogs'),
            data.get('subjects', ''), data.get('fee_status', 'Paid'),
            record_id,
        )
    )
    db.commit()
    return True


# ─── Predictions ─────────────────────────────────────────

def save_prediction(data):
    """Save a prediction result. Returns new row id."""
    db = get_db()
    cursor = db.execute(
        """INSERT INTO predictions
           (student_id, predicted_class, dropout_prob, non_dropout_prob, risk_level)
           VALUES (?, ?, ?, ?, ?)""",
        (
            data.get('student_id', ''),
            data.get('predicted_class', ''),
            data.get('dropout_prob', 0.0),
            data.get('non_dropout_prob', 0.0),
            data.get('risk_level', 'Low'),
        )
    )
    db.commit()
    return cursor.lastrowid


def save_predictions_bulk(rows):
    """Batch-insert multiple prediction dicts in a single transaction."""
    if not rows:
        return 0
    db = get_db()
    db.executemany(
        """INSERT INTO predictions
           (student_id, predicted_class, dropout_prob, non_dropout_prob, risk_level)
           VALUES (?, ?, ?, ?, ?)""",
        [
            (
                r.get('student_id', ''),
                r.get('predicted_class', ''),
                r.get('dropout_prob', 0.0),
                r.get('non_dropout_prob', 0.0),
                r.get('risk_level', 'Low'),
            )
            for r in rows
        ],
    )
    db.commit()
    return len(rows)


def get_all_predictions():
    """Retrieve all prediction records."""
    db = get_db()
    rows = db.execute("SELECT * FROM predictions ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


def get_student_predictions(student_id_text):
    """Retrieve predictions for a student by their student_id text."""
    db = get_db()
    rows = db.execute(
        "SELECT * FROM predictions WHERE student_id = ? ORDER BY created_at DESC",
        (student_id_text,)
    ).fetchall()
    return [dict(r) for r in rows]


# ─── Model Info ──────────────────────────────────────────

def save_model_info(data):
    """Save model information (replaces any existing row)."""
    db = get_db()
    db.execute("DELETE FROM model_info")
    db.execute(
        """INSERT INTO model_info
           (algorithm, accuracy, precision_score, recall, f1, roc_auc,
            features_used, model_path, confusion_matrix)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            data.get('algorithm', ''),
            data.get('accuracy', 0.0),
            data.get('precision_score', 0.0),
            data.get('recall', 0.0),
            data.get('f1', 0.0),
            data.get('roc_auc', 0.0),
            data.get('features_used', '[]'),
            data.get('model_path', ''),
            data.get('confusion_matrix', ''),
        )
    )
    db.commit()


def get_model_info():
    """Retrieve the current model information."""
    db = get_db()
    row = db.execute("SELECT * FROM model_info ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


# ─── Dataset Stats ───────────────────────────────────────

def save_dataset_stats(stats):
    """Save dataset statistics (replaces any existing row)."""
    db = get_db()
    db.execute("DELETE FROM dataset_stats")
    db.execute(
        """INSERT INTO dataset_stats
           (total_records, unique_students, dropout_count, non_dropout_count, departments)
           VALUES (?, ?, ?, ?, ?)""",
        (
            stats.get('total_records', 0),
            stats.get('unique_students', 0),
            stats.get('dropout_count', 0),
            stats.get('non_dropout_count', 0),
            stats.get('departments', '[]'),
        )
    )
    db.commit()


def get_dataset_stats():
    """Retrieve dataset statistics."""
    db = get_db()
    row = db.execute("SELECT * FROM dataset_stats ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


# ─── Dashboard Helpers ───────────────────────────────────

def get_dashboard_stats():
    """Return combined statistics from students table and dataset_stats."""
    db = get_db()

    # Manual students
    total = db.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    active = db.execute("SELECT COUNT(*) FROM students WHERE status != 'Dropout'").fetchone()[0]
    dropout = db.execute("SELECT COUNT(*) FROM students WHERE status = 'Dropout'").fetchone()[0]

    # Add dataset stats if available (use matching denominator for counts)
    ds = get_dataset_stats()
    if ds:
        ds_dropout = ds.get('dropout_count', 0) or 0
        ds_non_dropout = ds.get('non_dropout_count', 0) or 0
        ds_total = ds_dropout + ds_non_dropout
        if ds_total == 0:
            ds_total = ds.get('unique_students', 0) or 0
        total += ds_total
        dropout += ds_dropout
        active += ds_non_dropout

    rate = round((dropout / total * 100), 1) if total > 0 else 0.0

    return {
        'total_students': total,
        'active_students': active,
        'dropout_students': dropout,
        'dropout_rate': rate,
    }


def get_dept_stats():
    """Return department-wise student statistics."""
    db = get_db()
    rows = db.execute('''
        SELECT department,
               COUNT(*) as total,
               SUM(CASE WHEN status = 'Dropout' THEN 1 ELSE 0 END) as dropout
        FROM students
        WHERE department IS NOT NULL AND department != ''
        GROUP BY department
        ORDER BY total DESC
    ''').fetchall()

    result = []
    for r in rows:
        total = r['total'] or 0
        drp = r['dropout'] or 0
        rate = round((drp / total * 100), 1) if total > 0 else 0.0
        result.append({
            'department': r['department'],
            'total': total,
            'dropout': drp,
            'rate': rate,
        })
    return result


def get_year_stats():
    """Return year-wise student statistics."""
    db = get_db()
    rows = db.execute('''
        SELECT admission_year as year,
               COUNT(*) as total,
               SUM(CASE WHEN status = 'Dropout' THEN 1 ELSE 0 END) as dropout
        FROM students
        WHERE admission_year IS NOT NULL
        GROUP BY admission_year
        ORDER BY admission_year ASC
    ''').fetchall()

    result = []
    for r in rows:
        total = r['total'] or 0
        drp = r['dropout'] or 0
        rate = round((drp / total * 100), 1) if total > 0 else 0.0
        result.append({
            'year': r['year'],
            'total': total,
            'dropout': drp,
            'rate': rate,
        })
    return result


def get_recent_students(limit=10):
    """Return the most recently added students."""
    db = get_db()
    rows = db.execute(
        "SELECT * FROM students ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]


def get_high_risk_students(limit=10):
    """Return students with High risk predictions."""
    db = get_db()
    rows = db.execute('''
        SELECT p.student_id, p.risk_level, p.dropout_prob, p.created_at,
               s.name, s.department
        FROM predictions p
        LEFT JOIN students s ON p.student_id = s.student_id
        WHERE p.risk_level = 'High'
        ORDER BY p.dropout_prob DESC, p.created_at DESC
        LIMIT ?
    ''', (limit,)).fetchall()
    return [dict(r) for r in rows]
