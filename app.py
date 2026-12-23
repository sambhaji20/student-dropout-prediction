import os
import json
import csv
import io
from datetime import datetime
from functools import wraps
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session,
    send_file,
    jsonify,
    Response,
)
import pandas as pd
from werkzeug.security import check_password_hash

from database import (
    init_db,
    get_db,
    add_student,
    get_all_students,
    get_student,
    update_student,
    delete_student,
    add_academic_record,
    get_academic_records,
    save_prediction,
    save_predictions_bulk,
    get_all_predictions,
    get_student_predictions,
    save_model_info,
    get_model_info,
    save_dataset_stats,
    get_dataset_stats,
    get_dashboard_stats,
    get_dept_stats,
    get_year_stats,
    get_recent_students,
    get_high_risk_students,
    get_admin,
)
from ml_engine import (
    load_dataset,
    preprocess_dataset,
    train_and_compare,
    save_model,
    load_model,
    predict_single,
    predict_bulk,
)
from forecasting import compute_yearly_stats, forecast_next_year

# ---------------------------------------------------------
# App Configuration & Setup
# ---------------------------------------------------------
app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'studentguard-secret-key-2024')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_LOCAL_DATA_PATH = os.path.join(BASE_DIR, 'data', 'dataset_2021_hash.csv')
DATASET_PATH = os.environ.get(
    'DATASET_PATH',
    _LOCAL_DATA_PATH if os.path.exists(_LOCAL_DATA_PATH)
    else r'c:\Users\asus\Downloads\dataset_2021_hash\dataset_2021_hash.csv',
)

UPLOADS_DIR = os.path.join(BASE_DIR, 'uploads')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')
INSTANCE_DIR = os.path.join(BASE_DIR, 'instance')

for directory in [UPLOADS_DIR, MODELS_DIR, OUTPUTS_DIR, INSTANCE_DIR]:
    os.makedirs(directory, exist_ok=True)

# Initialize database schema and default admin
init_db(app)

DEPARTMENTS = [
    'Computer Science',
    'Electronics',
    'Mechanical',
    'Civil',
    'Electrical',
    'Information Technology',
    'Chemical',
    'Biotechnology',
]

COURSES = [
    'B.Tech',
    'M.Tech',
    'B.Sc',
    'M.Sc',
    'BCA',
    'MCA',
    'B.Com',
    'M.Com',
    'BA',
    'MA',
]

SUGGESTIONS = [
    {
        'icon': '📋',
        'title': 'Attendance Improvement Plan',
        'desc': 'Implement daily attendance tracking and follow-up with students showing declining attendance patterns.',
    },
    {
        'icon': '🧠',
        'title': 'Academic Counselling',
        'desc': 'Schedule regular one-on-one counselling sessions to address academic challenges and mental health.',
    },
    {
        'icon': '📚',
        'title': 'Extra Classes & Tutorials',
        'desc': 'Arrange supplementary classes and peer tutoring for subjects with low performance.',
    },
    {
        'icon': '👨\u200d🏫',
        'title': 'Faculty Mentor Assignment',
        'desc': 'Assign a dedicated faculty mentor for personalized academic guidance and support.',
    },
    {
        'icon': '💰',
        'title': 'Scholarship & Financial Aid',
        'desc': 'Review eligibility for scholarships, fee waivers, and financial assistance programs.',
    },
    {
        'icon': '📊',
        'title': 'Monthly Progress Monitoring',
        'desc': 'Set up monthly progress reviews to track improvement and adjust support strategies.',
    },
]

REPORT_TYPES = {
    'dropout': 'Dropout Analysis Report',
    'department': 'Department-wise Performance Report',
    'semester': 'Semester-wise Risk Report',
    'year': 'Yearly Admission & Dropout Report',
    'high_risk': 'High Risk Students Report',
}

DATASET_DISCLAIMER = (
    "This application uses a prototype dataset from a Spanish university (hashed/anonymized). "
    "It is intended for demonstration purposes only and has NOT been validated for Indian college "
    "students or any specific institution."
)

FORECAST_DISCLAIMER = (
    "Reliable forecasting requires multiple years of actual institutional data. "
    "The current dataset may not provide sufficient temporal coverage for accurate year-over-year projections."
)


# ---------------------------------------------------------
# Context Processor & Decorators
# ---------------------------------------------------------
@app.context_processor
def inject_template_globals():
    return {
        'dataset_disclaimer': DATASET_DISCLAIMER,
        'forecast_disclaimer': FORECAST_DISCLAIMER,
        'departments_list': DEPARTMENTS,
        'courses_list': COURSES,
        'now': datetime.now(),
    }


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get('logged_in'):
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)

    return decorated_function


def read_uploaded_dataframe(file):
    """Return a pandas DataFrame for CSV/Excel uploads with common delimiter fallbacks."""
    filename = (file.filename or '').lower()
    if not filename:
        raise ValueError('No file selected.')

    file.seek(0)

    try:
        if filename.endswith('.csv'):
            try:
                return pd.read_csv(file)
            except Exception:
                file.seek(0)
                return pd.read_csv(file, sep=';', decimal=',')

        if filename.endswith(('.xlsx', '.xls', '.xlsm')):
            file.seek(0)
            return pd.read_excel(file)

        raise ValueError('Unsupported file format. Please upload a CSV or Excel file.')
    except Exception as exc:
        raise ValueError(f'Unable to read the uploaded file. {exc}') from exc


# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------
def generate_report_data(report_type):
    db = get_db()
    if report_type == 'dropout':
        title = "Dropout Analysis Report"
        headers = [
            "Student ID",
            "Name",
            "Department",
            "Course",
            "Admission Year",
            "Semester",
            "Status",
            "Risk Level",
            "Dropout Prob",
        ]
        rows = db.execute('''
            SELECT s.student_id, s.name, s.department, s.course, s.admission_year, s.semester, s.status,
                   COALESCE(p.risk_level, 'N/A') as risk_level,
                   COALESCE(ROUND(p.dropout_prob * 100, 1) || '%', 'N/A') as dropout_prob
            FROM students s
            LEFT JOIN (
                SELECT student_id, risk_level, dropout_prob, MAX(created_at)
                FROM predictions
                GROUP BY student_id
            ) p ON s.student_id = p.student_id
            WHERE s.status = 'Dropout' OR p.risk_level = 'High'
            ORDER BY s.admission_year DESC, s.name ASC
        ''').fetchall()

        if not rows:
            rows = db.execute('''
                SELECT s.student_id, s.name, s.department, s.course, s.admission_year, s.semester, s.status,
                       COALESCE(p.risk_level, 'N/A') as risk_level,
                       COALESCE(ROUND(p.dropout_prob * 100, 1) || '%', 'N/A') as dropout_prob
                FROM students s
                LEFT JOIN (
                    SELECT student_id, risk_level, dropout_prob, MAX(created_at)
                    FROM predictions
                    GROUP BY student_id
                ) p ON s.student_id = p.student_id
                ORDER BY s.id DESC
            ''').fetchall()

        data_rows = [list(r) for r in rows]
        return {
            'title': title,
            'type': report_type,
            'headers': headers,
            'rows': data_rows,
            'count': len(data_rows),
        }

    elif report_type == 'department':
        title = "Department-wise Performance Report"
        headers = [
            "Department",
            "Total Students",
            "Active Students",
            "Dropout Students",
            "Dropout Rate (%)",
        ]
        dept_stats = get_dept_stats()
        data_rows = []
        for d in dept_stats:
            total = d.get('total', 0)
            dropout = d.get('dropout', 0)
            active = total - dropout
            rate = d.get('rate', 0.0)
            data_rows.append([
                d.get('department', 'Unknown'),
                total,
                active,
                dropout,
                f"{rate}%",
            ])
        return {
            'title': title,
            'type': report_type,
            'headers': headers,
            'rows': data_rows,
            'count': len(data_rows),
        }

    elif report_type == 'semester':
        title = "Semester-wise Risk Report"
        headers = [
            "Semester",
            "Total Students",
            "Active Students",
            "Dropout Students",
            "Dropout Rate (%)",
            "Avg Attendance (%)",
            "Avg Marks (%)",
        ]
        rows = db.execute('''
            SELECT s.semester,
                   COUNT(DISTINCT s.id) as total,
                   SUM(CASE WHEN s.status != 'Dropout' THEN 1 ELSE 0 END) as active,
                   SUM(CASE WHEN s.status = 'Dropout' THEN 1 ELSE 0 END) as dropout,
                   ROUND(AVG(a.attendance), 1) as avg_attendance,
                   ROUND(AVG(a.marks), 1) as avg_marks
            FROM students s
            LEFT JOIN academic_records a ON s.id = a.student_id AND s.semester = a.semester
            WHERE s.semester IS NOT NULL
            GROUP BY s.semester
            ORDER BY s.semester ASC
        ''').fetchall()
        data_rows = []
        for r in rows:
            tot = r['total'] or 0
            drp = r['dropout'] or 0
            rate = round((drp / tot * 100), 1) if tot > 0 else 0.0
            data_rows.append([
                f"Semester {r['semester']}",
                tot,
                r['active'] or 0,
                drp,
                f"{rate}%",
                f"{r['avg_attendance'] or 0.0}%",
                f"{r['avg_marks'] or 0.0}%",
            ])
        return {
            'title': title,
            'type': report_type,
            'headers': headers,
            'rows': data_rows,
            'count': len(data_rows),
        }

    elif report_type == 'year':
        title = "Yearly Admission & Dropout Report"
        headers = [
            "Admission Year",
            "Total Enrolled",
            "Active Students",
            "Dropout Students",
            "Dropout Rate (%)",
        ]
        year_stats = get_year_stats()
        data_rows = []
        for y in year_stats:
            total = y.get('total', 0)
            dropout = y.get('dropout', 0)
            active = total - dropout
            rate = y.get('rate', 0.0)
            data_rows.append([
                y.get('year', 'N/A'),
                total,
                active,
                dropout,
                f"{rate}%",
            ])
        return {
            'title': title,
            'type': report_type,
            'headers': headers,
            'rows': data_rows,
            'count': len(data_rows),
        }

    elif report_type == 'high_risk':
        title = "High Risk Students Report"
        headers = [
            "Student ID",
            "Name",
            "Department",
            "Semester",
            "Dropout Probability (%)",
            "Risk Level",
            "Assessed On",
        ]
        rows = db.execute('''
            SELECT p.student_id,
                   COALESCE(s.name, 'N/A') as name,
                   COALESCE(s.department, 'N/A') as department,
                   COALESCE(s.semester, 1) as semester,
                   ROUND(p.dropout_prob * 100, 1) || '%' as dropout_prob,
                   p.risk_level,
                   p.created_at
            FROM predictions p
            LEFT JOIN students s ON p.student_id = s.student_id
            WHERE p.risk_level = 'High'
            ORDER BY p.dropout_prob DESC, p.created_at DESC
        ''').fetchall()
        data_rows = [list(r) for r in rows]
        return {
            'title': title,
            'type': report_type,
            'headers': headers,
            'rows': data_rows,
            'count': len(data_rows),
        }

    return {
        'title': "Report",
        'type': report_type,
        'headers': [],
        'rows': [],
        'count': 0,
    }


# ---------------------------------------------------------
# Core Navigation & Auth Routes
# ---------------------------------------------------------
@app.route('/')
def index():
    if session.get('logged_in'):
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if session.get('logged_in'):
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        admin = None
        try:
            admin = get_admin(username)
        except TypeError:
            try:
                admin = get_admin()
            except Exception:
                admin = None
        except Exception:
            admin = None

        if not admin:
            db = get_db()
            admin = db.execute("SELECT * FROM admin WHERE username = ?", (username,)).fetchone()

        if admin and check_password_hash(admin['password_hash'], password):
            session['logged_in'] = True
            session['username'] = admin['username']
            session['admin_id'] = admin['id']
            flash('Login successful. Welcome to StudentGuard!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password.', 'danger')

    return render_template('login.html')


@app.route('/logout', methods=['GET'])
def logout():
    session.clear()
    flash('You have been logged out successfully.', 'info')
    return redirect(url_for('login'))


# ---------------------------------------------------------
# Dashboard
# ---------------------------------------------------------
@app.route('/dashboard', methods=['GET'])
@login_required
def dashboard():
    stats = get_dashboard_stats()
    dept_stats = get_dept_stats()
    year_stats = get_year_stats()
    recent_students = get_recent_students(limit=10)
    high_risk = get_high_risk_students(limit=10)

    # Compute semester-level analytics
    db = get_db()
    sem_rows = db.execute('''
        SELECT semester, COUNT(*) as total,
               SUM(CASE WHEN status = 'Dropout' THEN 1 ELSE 0 END) as dropout
        FROM students
        WHERE semester IS NOT NULL
        GROUP BY semester
        ORDER BY semester ASC
    ''').fetchall()

    semester_stats = []
    for r in sem_rows:
        tot = r['total'] or 0
        drp = r['dropout'] or 0
        rate = round((drp / tot * 100), 1) if tot > 0 else 0.0
        semester_stats.append({
            'semester': r['semester'],
            'total': tot,
            'dropout': drp,
            'rate': rate,
        })

    return render_template(
        'dashboard.html',
        stats=stats,
        dept_stats=dept_stats,
        semester_stats=semester_stats,
        year_stats=year_stats,
        recent_students=recent_students,
        high_risk=high_risk,
    )


# ---------------------------------------------------------
# Admission & Bulk Import
# ---------------------------------------------------------
@app.route('/admission', methods=['GET', 'POST'])
@login_required
def admission():
    if request.method == 'POST':
        student_id = request.form.get('student_id', '').strip()
        name = request.form.get('name', '').strip()

        if not student_id or not name:
            flash('Student ID and Full Name are required.', 'danger')
            return render_template('admission.html', departments=DEPARTMENTS, courses=COURSES)

        try:
            admission_year = int(request.form.get('admission_year', datetime.now().year))
        except (ValueError, TypeError):
            admission_year = datetime.now().year

        try:
            semester = int(request.form.get('semester', 1))
        except (ValueError, TypeError):
            semester = 1

        data = {
            'student_id': student_id,
            'name': name,
            'gender': request.form.get('gender', 'Other'),
            'dob': request.form.get('dob', ''),
            'department': request.form.get('department', DEPARTMENTS[0]),
            'course': request.form.get('course', COURSES[0]),
            'admission_year': admission_year,
            'semester': semester,
            'email': request.form.get('email', '').strip(),
            'phone': request.form.get('phone', '').strip(),
            'status': request.form.get('status', 'Active'),
        }

        try:
            add_student(data)
            flash(f'Student {name} ({student_id}) enrolled successfully!', 'success')
            return redirect(url_for('admission'))
        except Exception as e:
            flash(f'Failed to enroll student: {str(e)}', 'danger')
            return render_template('admission.html', departments=DEPARTMENTS, courses=COURSES)

    return render_template('admission.html', departments=DEPARTMENTS, courses=COURSES)


@app.route('/admission/import', methods=['POST'])
@login_required
def admission_import():
    file = request.files.get('file')
    if not file or file.filename == '':
        flash('No file selected. Please select a CSV or Excel file to import.', 'danger')
        return redirect(url_for('admission'))

    filename = file.filename.lower()
    try:
        try:
            df = read_uploaded_dataframe(file)
        except ValueError as exc:
            flash(str(exc), 'danger')
            return redirect(url_for('admission'))

        # Map common column aliases to database schema fields
        col_map = {}
        for c in df.columns:
            clean = str(c).strip().lower().replace(' ', '_')
            if clean in ['student_id', 'id', 'roll_no', 'dni_hash', 'rollnumber', 'enrollment_no']:
                col_map['student_id'] = c
            elif clean in ['name', 'student_name', 'nombre', 'full_name']:
                col_map['name'] = c
            elif clean in ['gender', 'sex', 'sexo']:
                col_map['gender'] = c
            elif clean in ['dob', 'date_of_birth', 'birth_date', 'fecha_nacimiento']:
                col_map['dob'] = c
            elif clean in ['department', 'dept', 'departamento', 'branch']:
                col_map['department'] = c
            elif clean in ['course', 'program', 'carrera', 'degree']:
                col_map['course'] = c
            elif clean in ['admission_year', 'year', 'anyo_ingreso', 'batch']:
                col_map['admission_year'] = c
            elif clean in ['semester', 'sem', 'curso']:
                col_map['semester'] = c
            elif clean in ['email', 'mail', 'correo']:
                col_map['email'] = c
            elif clean in ['phone', 'mobile', 'telefono', 'contact']:
                col_map['phone'] = c
            elif clean in ['status', 'estado']:
                col_map['status'] = c

        if 'student_id' not in col_map or 'name' not in col_map:
            flash('File must contain at least Student ID and Name columns.', 'danger')
            return redirect(url_for('admission'))

        success_count = 0
        error_count = 0

        for _, row in df.iterrows():
            sid = str(row[col_map['student_id']]).strip()
            name = str(row[col_map['name']]).strip()
            if not sid or not name or sid == 'nan' or name == 'nan':
                error_count += 1
                continue

            adm_year = datetime.now().year
            if 'admission_year' in col_map:
                try:
                    adm_year = int(row[col_map['admission_year']])
                except (ValueError, TypeError):
                    adm_year = datetime.now().year

            sem = 1
            if 'semester' in col_map:
                try:
                    sem = int(row[col_map['semester']])
                except (ValueError, TypeError):
                    sem = 1

            student_data = {
                'student_id': sid,
                'name': name,
                'gender': str(row[col_map['gender']]).strip() if 'gender' in col_map and pd.notna(row[col_map['gender']]) else 'Other',
                'dob': str(row[col_map['dob']]).strip() if 'dob' in col_map and pd.notna(row[col_map['dob']]) else '',
                'department': str(row[col_map['department']]).strip() if 'department' in col_map and pd.notna(row[col_map['department']]) else DEPARTMENTS[0],
                'course': str(row[col_map['course']]).strip() if 'course' in col_map and pd.notna(row[col_map['course']]) else COURSES[0],
                'admission_year': adm_year,
                'semester': sem,
                'email': str(row[col_map['email']]).strip() if 'email' in col_map and pd.notna(row[col_map['email']]) else '',
                'phone': str(row[col_map['phone']]).strip() if 'phone' in col_map and pd.notna(row[col_map['phone']]) else '',
                'status': str(row[col_map['status']]).strip() if 'status' in col_map and pd.notna(row[col_map['status']]) else 'Active',
            }

            try:
                add_student(student_data)
                success_count += 1
            except Exception:
                error_count += 1

        flash(
            f'Data import finished: {success_count} students added successfully ({error_count} skipped/errors).',
            'success' if success_count > 0 else 'warning',
        )
    except Exception as e:
        flash(f'Failed to process upload file: {str(e)}', 'danger')

    return redirect(url_for('admission'))


# ---------------------------------------------------------
# Student Management
# ---------------------------------------------------------
@app.route('/students', methods=['GET'])
@login_required
def students():
    search = request.args.get('search', '').strip()
    dept_filter = request.args.get('dept_filter', '').strip()
    year_filter = request.args.get('year_filter', '').strip()

    year_val = None
    if year_filter:
        try:
            year_val = int(year_filter)
        except ValueError:
            year_val = None

    student_list = get_all_students(
        search=search if search else None,
        department=dept_filter if dept_filter else None,
        year=year_val,
    )

    db = get_db()
    years_rows = db.execute(
        "SELECT DISTINCT admission_year FROM students WHERE admission_year IS NOT NULL ORDER BY admission_year DESC"
    ).fetchall()
    years = [r['admission_year'] for r in years_rows]
    if not years:
        current_y = datetime.now().year
        years = list(range(current_y, current_y - 5, -1))

    return render_template(
        'students.html',
        students=student_list,
        departments=DEPARTMENTS,
        years=years,
        search=search,
        dept_filter=dept_filter,
        year_filter=year_filter,
    )


@app.route('/students/<int:id>', methods=['GET'])
@login_required
def student_profile(id):
    student = get_student(id)
    if not student:
        flash('Student not found.', 'danger')
        return redirect(url_for('students'))

    records = get_academic_records(id)
    predictions = get_student_predictions(student['student_id'])

    return render_template(
        'student_profile.html',
        student=student,
        records=records,
        predictions=predictions,
    )


@app.route('/students/<int:id>/edit', methods=['POST'])
@login_required
def edit_student(id):
    student = get_student(id)
    if not student:
        flash('Student not found.', 'danger')
        return redirect(url_for('students'))

    admission_year = request.form.get('admission_year')
    try:
        admission_year = int(admission_year) if admission_year else student['admission_year']
    except (ValueError, TypeError):
        admission_year = student['admission_year']

    semester = request.form.get('semester')
    try:
        semester = int(semester) if semester else student['semester']
    except (ValueError, TypeError):
        semester = student['semester']

    data = {
        'name': request.form.get('name', student['name']).strip(),
        'gender': request.form.get('gender', student['gender']),
        'dob': request.form.get('dob', student['dob']),
        'department': request.form.get('department', student['department']),
        'course': request.form.get('course', student['course']),
        'admission_year': admission_year,
        'semester': semester,
        'email': request.form.get('email', student['email']).strip(),
        'phone': request.form.get('phone', student['phone']).strip(),
        'status': request.form.get('status', student['status']),
    }

    update_student(id, data)
    flash('Student profile updated successfully.', 'success')
    return redirect(url_for('student_profile', id=id))


@app.route('/students/<int:id>/delete', methods=['POST'])
@login_required
def remove_student(id):
    delete_student(id)
    flash('Student record deleted successfully.', 'success')
    return redirect(url_for('students'))


@app.route('/students/<int:id>/academic', methods=['POST'])
@login_required
def add_academic(id):
    student = get_student(id)
    if not student:
        flash('Student not found.', 'danger')
        return redirect(url_for('students'))

    try:
        semester = int(request.form.get('semester', 1))
        attendance = float(request.form.get('attendance', 0.0))
        marks = float(request.form.get('marks', 0.0))
        credits_enrolled = float(request.form.get('credits_enrolled', 0.0))
        credits_completed = float(request.form.get('credits_completed', 0.0))
        backlogs = int(request.form.get('backlogs', 0))
    except (ValueError, TypeError):
        flash('Invalid numeric value provided for academic record.', 'danger')
        return redirect(url_for('student_profile', id=id))

    record_data = {
        'semester': semester,
        'attendance': attendance,
        'marks': marks,
        'credits_enrolled': credits_enrolled,
        'credits_completed': credits_completed,
        'backlogs': backlogs,
        'subjects': request.form.get('subjects', '').strip(),
        'fee_status': request.form.get('fee_status', 'Paid'),
    }

    add_academic_record(id, record_data)
    flash('Academic record added successfully.', 'success')
    return redirect(url_for('student_profile', id=id))


# ---------------------------------------------------------
# ML Model Training & Evaluation
# ---------------------------------------------------------
@app.route('/train', methods=['GET', 'POST'])
@login_required
def train():
    if request.method == 'POST':
        dataset_path = request.form.get('dataset_path', DATASET_PATH).strip()
        if not dataset_path:
            dataset_path = DATASET_PATH

        if not os.path.exists(dataset_path):
            flash(f'Dataset file not found at: {dataset_path}. Please verify the path.', 'danger')
            model_info = get_model_info()
            return render_template(
                'train_model.html',
                model_info=model_info,
                results=None,
                dataset_path=dataset_path,
            )

        try:
            # 1. Load dataset
            df = load_dataset(dataset_path)

            # 2. Preprocess dataset
            preprocessed = preprocess_dataset(df)

            # 3. Train & compare models
            results = train_and_compare(preprocessed)

            # 4. Save best model artifacts
            model_path = save_model(results, save_dir=MODELS_DIR)

            # 5. Save best model info in database
            best_idx = results.get('best_model_index', 0)
            best_metrics = results['models'][best_idx]
            save_model_info({
                'algorithm': results.get('best_model_name', best_metrics['name']),
                'accuracy': best_metrics['accuracy'],
                'precision_score': best_metrics['precision'],
                'recall': best_metrics['recall'],
                'f1': best_metrics['f1'],
                'roc_auc': best_metrics['roc_auc'],
                'features_used': json.dumps(results['feature_names']),
                'model_path': model_path,
                'confusion_matrix': json.dumps(best_metrics.get('confusion_matrix', [])),
            })

            # 6. Compute & save dataset stats (student-level counts matching unique_students)
            total_records = len(df)
            if 'dni_hash' in df.columns and 'abandono_hash' in df.columns:
                valid_df = df[df['abandono_hash'].isin(['A', 'B'])]
                student_targets = (
                    valid_df.groupby('dni_hash')['abandono_hash']
                    .agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0])
                )
                unique_students = int(len(student_targets))
                dropout_count = int((student_targets == 'A').sum())
                non_dropout_count = int((student_targets == 'B').sum())
            else:
                unique_students = int(df['dni_hash'].nunique()) if 'dni_hash' in df.columns else total_records
                dropout_count = int((df['abandono_hash'] == 'A').sum()) if 'abandono_hash' in df.columns else 0
                non_dropout_count = int((df['abandono_hash'] == 'B').sum()) if 'abandono_hash' in df.columns else 0
            save_dataset_stats({
                'total_records': total_records,
                'unique_students': unique_students,
                'dropout_count': dropout_count,
                'non_dropout_count': non_dropout_count,
                'departments': json.dumps(DEPARTMENTS),
            })

            model_info = get_model_info()
            flash(
                f"Model training complete! Best Model: {results['best_model_name']} "
                f"with {results['models'][best_idx]['accuracy'] * 100:.2f}% accuracy.",
                'success',
            )
            return render_template(
                'train_model.html',
                model_info=model_info,
                results=results,
                dataset_path=dataset_path,
            )
        except Exception as e:
            flash(f'Model training failed: {str(e)}', 'danger')
            model_info = get_model_info()
            return render_template(
                'train_model.html',
                model_info=model_info,
                results=None,
                dataset_path=dataset_path,
            )

    model_info = get_model_info()
    return render_template(
        'train_model.html',
        model_info=model_info,
        results=None,
        dataset_path=DATASET_PATH,
    )


# ---------------------------------------------------------
# Single Student Prediction
# ---------------------------------------------------------
@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    artifacts = load_model(MODELS_DIR)
    model_ready = artifacts is not None
    features = artifacts.get('feature_names', []) if model_ready else []

    if request.method == 'POST':
        if not model_ready:
            flash('No trained model found. Please train a model before making predictions.', 'warning')
            return redirect(url_for('train'))

        feature_values = {}
        for feat in features:
            val = request.form.get(feat)
            if val is not None and val.strip() != '':
                try:
                    feature_values[feat] = float(val)
                except ValueError:
                    feature_values[feat] = val.strip()
            else:
                feature_values[feat] = 0.0

        student_id = request.form.get('student_id', '').strip()
        student_name = request.form.get('student_name', '').strip()

        if student_id and not student_name:
            db = get_db()
            st = db.execute("SELECT name FROM students WHERE student_id = ?", (student_id,)).fetchone()
            if st:
                student_name = st['name']

        try:
            result = predict_single(artifacts, feature_values)

            pred_id = save_prediction({
                'student_id': student_id if student_id else 'Anonymous',
                'predicted_class': result['predicted_class'],
                'dropout_prob': result['dropout_probability'],
                'non_dropout_prob': result['non_dropout_probability'],
                'risk_level': result['risk_level'],
            })

            result['id'] = pred_id
            result['student_id'] = student_id if student_id else 'N/A'
            result['student_name'] = student_name if student_name else 'N/A'
            result['feature_values'] = feature_values

            return render_template(
                'prediction_result.html',
                result=result,
                suggestions=SUGGESTIONS,
            )
        except Exception as e:
            flash(f'Prediction error: {str(e)}', 'danger')
            return render_template('prediction.html', features=features, model_ready=model_ready)

    return render_template('prediction.html', features=features, model_ready=model_ready)


# ---------------------------------------------------------
# Bulk Student Prediction
# ---------------------------------------------------------
@app.route('/bulk-predict', methods=['GET', 'POST'])
@login_required
def bulk_predict():
    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            flash('Please upload a CSV or Excel file for bulk prediction.', 'danger')
            return render_template(
                'bulk_prediction.html',
                results=None,
                errors=['No file was uploaded.'],
                download_file=None,
            )

        artifacts = load_model(MODELS_DIR)
        if not artifacts:
            flash('No trained model found. Please train a model first.', 'warning')
            return redirect(url_for('train'))

        filename = file.filename.lower()
        try:
            try:
                df = read_uploaded_dataframe(file)
            except ValueError as exc:
                flash(str(exc), 'danger')
                return render_template(
                    'bulk_prediction.html',
                    results=None,
                    errors=[str(exc)],
                    download_file=None,
                )

            predictions = predict_bulk(artifacts, df)

            col_map = {str(c).strip().lower(): c for c in df.columns}
            id_col = None
            for col in ['student_id', 'dni_hash', 'id', 'roll_no', 'enrollment_no']:
                if col in col_map:
                    id_col = col_map[col]
                    break

            name_col = None
            for col in ['name', 'student_name', 'nombre', 'full_name']:
                if col in col_map:
                    name_col = col_map[col]
                    break

            results_list = []
            db_rows = []
            high_count = 0
            med_count = 0
            low_count = 0
            id_values = df[id_col].tolist() if id_col else None
            name_values = df[name_col].tolist() if name_col else None

            for i, pred in enumerate(predictions):
                sid = str(id_values[i]) if id_values is not None else f'STUDENT_{i+1}'
                sname = str(name_values[i]) if name_values is not None else ''

                if pred['risk_level'] == 'High':
                    high_count += 1
                elif pred['risk_level'] == 'Medium':
                    med_count += 1
                else:
                    low_count += 1

                db_rows.append({
                    'student_id': sid,
                    'predicted_class': pred['predicted_class'],
                    'dropout_prob': pred['dropout_probability'],
                    'non_dropout_prob': pred['non_dropout_probability'],
                    'risk_level': pred['risk_level'],
                })

                item = dict(pred)
                item['student_id'] = sid
                item['name'] = sname
                results_list.append(item)

            # Single-transaction batch insert for performance
            save_predictions_bulk(db_rows)

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            out_filename = f'bulk_predictions_{timestamp}.csv'
            out_filepath = os.path.join(OUTPUTS_DIR, out_filename)

            out_df = df.copy()
            out_df['Predicted_Class'] = [p['predicted_class'] for p in predictions]
            out_df['Class_Label'] = [p['class_label'] for p in predictions]
            out_df['Dropout_Probability'] = [p['dropout_probability'] for p in predictions]
            out_df['Risk_Level'] = [p['risk_level'] for p in predictions]
            out_df.to_csv(out_filepath, index=False)

            matched = predictions[0].get('matched_features', 0) if predictions else 0
            total_feats = predictions[0].get('total_features', 0) if predictions else 0
            if total_feats and matched < total_feats:
                flash(
                    f'Note: Matched {matched} of {total_feats} model feature columns. '
                    f'Missing columns were filled with 0.',
                    'warning',
                )

            max_display = 500
            summary = {
                'total': len(results_list),
                'high': high_count,
                'medium': med_count,
                'low': low_count,
                'displayed': min(len(results_list), max_display),
                'truncated': len(results_list) > max_display,
            }

            flash(f'Bulk prediction completed successfully for {len(predictions)} records.', 'success')
            return render_template(
                'bulk_prediction.html',
                results=results_list[:max_display],
                summary=summary,
                errors=None,
                download_file=out_filename,
            )
        except Exception as e:
            flash(f'Error during bulk prediction: {str(e)}', 'danger')
            return render_template(
                'bulk_prediction.html',
                results=None,
                errors=[str(e)],
                download_file=None,
            )

    return render_template('bulk_prediction.html', results=None, errors=None, download_file=None)


@app.route('/download-output/<filename>', methods=['GET'])
@app.route('/outputs/<filename>', methods=['GET'])
@login_required
def download_output(filename):
    safe_filename = os.path.basename(filename)
    filepath = os.path.join(OUTPUTS_DIR, safe_filename)
    if os.path.exists(filepath):
        return send_file(filepath, as_attachment=True)
    flash('Requested output file was not found.', 'danger')
    return redirect(url_for('bulk_predict'))


# ---------------------------------------------------------
# Reports & Analytics
# ---------------------------------------------------------
@app.route('/reports', methods=['GET'])
@login_required
def reports():
    report_type = request.args.get('type', 'dropout')
    if report_type not in REPORT_TYPES:
        report_type = 'dropout'
    report_data = generate_report_data(report_type)
    return render_template(
        'reports.html',
        report_types=REPORT_TYPES,
        report_data=report_data,
        report_type=report_type,
    )


@app.route('/reports/generate', methods=['POST'])
@login_required
def reports_generate():
    report_type = request.form.get('report_type', 'dropout')
    if report_type not in REPORT_TYPES:
        report_type = 'dropout'
    report_data = generate_report_data(report_type)
    return render_template(
        'reports.html',
        report_types=REPORT_TYPES,
        report_data=report_data,
        report_type=report_type,
    )


@app.route('/reports/download/<report_type>', methods=['GET'])
@login_required
def download_report(report_type):
    if report_type not in REPORT_TYPES:
        report_type = 'dropout'
    report_data = generate_report_data(report_type)

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([report_data.get('title', 'StudentGuard Report')])
    writer.writerow([f"Generated On: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"])
    writer.writerow([])

    headers = report_data.get('headers', [])
    rows = report_data.get('rows', [])
    if headers:
        writer.writerow(headers)
    for row in rows:
        writer.writerow(row)

    output.seek(0)
    filename = f"studentguard_{report_type}_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ---------------------------------------------------------
# Class A vs B Comparison
# ---------------------------------------------------------
@app.route('/comparison', methods=['GET'])
@login_required
def comparison():
    model_info = get_model_info()
    dataset_stats = get_dataset_stats()

    if dataset_stats:
        a_count = dataset_stats.get('dropout_count', 0) or 0
        b_count = dataset_stats.get('non_dropout_count', 0) or 0
        class_sum = a_count + b_count
        unique_students = dataset_stats.get('unique_students', 0) or 0
        total = class_sum if class_sum > 0 else unique_students
        is_record_level = unique_students > 0 and class_sum != unique_students
        class_dist = {
            'class_a_count': a_count,
            'class_b_count': b_count,
            'total': total,
            'class_a_pct': round(a_count / total * 100, 1) if total > 0 else 0,
            'class_b_pct': round(b_count / total * 100, 1) if total > 0 else 0,
            'unique_students': unique_students,
            'is_record_level': is_record_level,
        }
    else:
        db = get_db()
        tot = db.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        drp = db.execute("SELECT COUNT(*) FROM students WHERE status = 'Dropout'").fetchone()[0]
        class_dist = {
            'class_a_count': drp,
            'class_b_count': tot - drp,
            'total': tot,
            'class_a_pct': round(drp / tot * 100, 1) if tot > 0 else 0,
            'class_b_pct': round((tot - drp) / tot * 100, 1) if tot > 0 else 0,
            'unique_students': tot,
            'is_record_level': False,
        }

    model_metrics = None
    if model_info:
        model_metrics = dict(model_info)
        model_metrics['precision'] = model_info.get('precision_score', 0.0)
        for key in ('accuracy', 'precision', 'recall', 'f1', 'roc_auc'):
            if model_metrics.get(key) is None:
                model_metrics[key] = 0.0
        cm_raw = model_info.get('confusion_matrix')
        if isinstance(cm_raw, str) and cm_raw.strip():
            try:
                parsed_cm = json.loads(cm_raw)
                model_metrics['confusion_matrix'] = parsed_cm if isinstance(parsed_cm, list) and len(parsed_cm) >= 2 else None
            except (ValueError, TypeError):
                model_metrics['confusion_matrix'] = None
        elif not (isinstance(cm_raw, list) and len(cm_raw) >= 2):
            model_metrics['confusion_matrix'] = None

    return render_template(
        'comparison.html',
        class_dist=class_dist,
        model_metrics=model_metrics,
        model_info=model_info,
    )


# ---------------------------------------------------------
# Next Year Forecast
# ---------------------------------------------------------
@app.route('/forecast', methods=['GET'])
@login_required
def forecast():
    yearly_stats = []
    if os.path.exists(DATASET_PATH):
        try:
            yearly_stats = compute_yearly_stats(DATASET_PATH)
        except Exception as e:
            print(f"Error computing yearly stats from dataset: {e}")

    if not yearly_stats:
        db_year_stats = get_year_stats()
        if db_year_stats:
            yearly_stats = [
                {
                    'year': y['year'],
                    'total': y['total'],
                    'dropout': y['dropout'],
                    'non_dropout': y['total'] - y['dropout'],
                    'rate': y['rate'],
                }
                for y in db_year_stats
                if y.get('year')
            ]

    forecast_data = None
    sufficient_data = len(yearly_stats) >= 3
    if yearly_stats:
        try:
            forecast_data = forecast_next_year(yearly_stats)
        except Exception as e:
            print(f"Error generating forecast: {e}")

    return render_template(
        'forecast.html',
        yearly_stats=yearly_stats,
        forecast=forecast_data,
        sufficient_data=sufficient_data,
        disclaimer=FORECAST_DISCLAIMER,
    )


# ---------------------------------------------------------
# Settings & Model Reset
# ---------------------------------------------------------
@app.route('/settings', methods=['GET'])
@login_required
def settings():
    model_info = get_model_info()
    db = get_db()

    total_students = db.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    total_records = db.execute("SELECT COUNT(*) FROM academic_records").fetchone()[0]
    total_predictions = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]

    db_stats = {
        'total_students': total_students,
        'total_records': total_records,
        'total_predictions': total_predictions,
        'db_path': os.path.join(INSTANCE_DIR, 'studentguard.db'),
    }

    dataset_loaded = os.path.exists(DATASET_PATH)

    return render_template(
        'settings.html',
        model_info=model_info,
        db_stats=db_stats,
        dataset_loaded=dataset_loaded,
        dataset_path=DATASET_PATH,
    )


@app.route('/settings/reset-model', methods=['POST'])
@login_required
def reset_model():
    # Remove all cached model files
    try:
        if os.path.exists(MODELS_DIR):
            for fname in os.listdir(MODELS_DIR):
                fpath = os.path.join(MODELS_DIR, fname)
                if os.path.isfile(fpath):
                    os.remove(fpath)
    except Exception as e:
        flash(f'Warning while removing model files: {str(e)}', 'warning')

    # Clear model_info records from database
    try:
        db = get_db()
        db.execute("DELETE FROM model_info")
        db.commit()
        flash('Model artifacts and database records reset successfully.', 'success')
    except Exception as e:
        flash(f'Failed to reset model info in database: {str(e)}', 'danger')

    return redirect(url_for('settings'))


# ---------------------------------------------------------
# Main Execution
# ---------------------------------------------------------
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=False)
