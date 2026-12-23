# StudentGuard — Complete Interface Specification

ALL files go under: c:\Users\asus\Documents\StudentGuard\

## Dataset Info
- Path: c:\Users\asus\Downloads\dataset_2021_hash\dataset_2021_hash.csv
- 153,121 rows (enrolment records), ~20,264 unique students
- Delimiter: semicolon (;), Decimal: comma (,)
- Student ID column: dni_hash
- Target column: abandono_hash → A = Dropout, B = Non-Dropout

### Columns to EXCLUDE from ML features
**Identifiers:** dni_hash, tit_hash, asi_hash, grupos_por_tipocredito_hash, campus_hash, nota10_hash, nota14_hash, estudios_p_hash, estudios_m_hash, desplazado_hash, nota_asig_hash
**Leakage/meta:** abandono_hash (target), baja_fecha, fecha_datos, caca, matricula_activa

### Categorical features (keep, encode):
tipo_ingreso, dedicacion, preferencia_seleccion, exento_npp, es_retitulado, es_adaptado, impagado_curso_mat

### Numeric features (examples):
anyo_ingreso, curso_mas_bajo, curso_mas_alto, cred_mat1-6, cred_sup_*, cred_mat_*, rendimiento_cuat_a, rendimiento_cuat_b, rendimiento_total, cred_sup_1o-6o, asig1, pract1, activ1, total1, rend_total_ultimo, rend_total_penultimo, rend_total_antepenultimo, pft_events_*, pft_days_logged_*, pft_visits_*, pft_assignment_submissions_*, pft_test_submissions_*, pft_total_minutes_*, n_wifi_days_*, resource_events_*, n_resource_days_*

---

## 1. Database Schema (database.py)

### Table: admin
| Column | Type | Constraints |
|--------|------|-------------|
| id | INTEGER | PRIMARY KEY AUTOINCREMENT |
| username | TEXT | UNIQUE NOT NULL |
| password_hash | TEXT | NOT NULL |

### Table: students
| Column | Type | Constraints |
|--------|------|-------------|
| id | INTEGER | PRIMARY KEY AUTOINCREMENT |
| student_id | TEXT | UNIQUE NOT NULL |
| name | TEXT | NOT NULL |
| gender | TEXT | |
| dob | TEXT | |
| department | TEXT | |
| course | TEXT | |
| admission_year | INTEGER | |
| semester | INTEGER | |
| email | TEXT | |
| phone | TEXT | |
| status | TEXT | DEFAULT 'Active' |
| created_at | TIMESTAMP | DEFAULT CURRENT_TIMESTAMP |

### Table: academic_records
| Column | Type | Constraints |
|--------|------|-------------|
| id | INTEGER | PRIMARY KEY AUTOINCREMENT |
| student_id | INTEGER | REFERENCES students(id) |
| semester | INTEGER | |
| attendance | REAL | |
| marks | REAL | |
| credits_enrolled | REAL | |
| credits_completed | REAL | |
| backlogs | INTEGER | DEFAULT 0 |
| subjects | TEXT | |
| fee_status | TEXT | DEFAULT 'Paid' |
| created_at | TIMESTAMP | DEFAULT CURRENT_TIMESTAMP |

### Table: predictions
| Column | Type | Constraints |
|--------|------|-------------|
| id | INTEGER | PRIMARY KEY AUTOINCREMENT |
| student_id | TEXT | |
| predicted_class | TEXT | |
| dropout_prob | REAL | |
| non_dropout_prob | REAL | |
| risk_level | TEXT | |
| created_at | TIMESTAMP | DEFAULT CURRENT_TIMESTAMP |

### Table: model_info
| Column | Type | Constraints |
|--------|------|-------------|
| id | INTEGER | PRIMARY KEY AUTOINCREMENT |
| algorithm | TEXT | |
| accuracy | REAL | |
| precision_score | REAL | |
| recall | REAL | |
| f1 | REAL | |
| roc_auc | REAL | |
| features_used | TEXT | JSON string |
| model_path | TEXT | |
| trained_at | TIMESTAMP | DEFAULT CURRENT_TIMESTAMP |

### Table: dataset_stats
| Column | Type | Constraints |
|--------|------|-------------|
| id | INTEGER | PRIMARY KEY AUTOINCREMENT |
| total_records | INTEGER | |
| unique_students | INTEGER | |
| dropout_count | INTEGER | |
| non_dropout_count | INTEGER | |
| departments | TEXT | JSON string |
| updated_at | TIMESTAMP | DEFAULT CURRENT_TIMESTAMP |

---

## 2. Database Functions (database.py)

```
init_db(app)         → Creates tables, default admin, registers close_db
get_db()             → Returns sqlite3.Connection with Row factory, from flask.g
close_db(e=None)     → Pops db from g
create_default_admin() → username='admin', password='admin123' (hashed with werkzeug)

add_student(data:dict) → int (new id)
get_all_students(search=None, department=None, year=None) → list[dict]
get_student(student_id:int) → dict|None
update_student(student_id:int, data:dict) → bool
delete_student(student_id:int) → bool

add_academic_record(student_id:int, data:dict) → int
get_academic_records(student_id:int) → list[dict]
update_academic_record(record_id:int, data:dict) → bool

save_prediction(data:dict) → int
get_all_predictions() → list[dict]
get_student_predictions(student_id_text:str) → list[dict]

save_model_info(data:dict) → None  (replaces any existing row)
get_model_info() → dict|None

save_dataset_stats(stats:dict) → None
get_dataset_stats() → dict|None

get_dashboard_stats() → dict with keys: total_students, active_students, dropout_students, dropout_rate
get_dept_stats() → list[dict] with keys: department, total, dropout, rate
get_year_stats() → list[dict] with keys: year, total, dropout, rate
get_recent_students(limit=10) → list[dict]
get_high_risk_students(limit=10) → list[dict]  (from predictions table, risk_level='High')
```

Use `from werkzeug.security import generate_password_hash, check_password_hash`.
DATABASE path: `instance/studentguard.db`

---

## 3. ML Engine Functions (ml_engine.py)

```python
IDENTIFIER_COLS = ['dni_hash','tit_hash','asi_hash','grupos_por_tipocredito_hash',
    'campus_hash','nota10_hash','nota14_hash','estudios_p_hash',
    'estudios_m_hash','desplazado_hash','nota_asig_hash']
LEAKAGE_COLS = ['abandono_hash','baja_fecha','fecha_datos','caca','matricula_activa']
TARGET_COL = 'abandono_hash'
```

```
load_dataset(csv_path:str) → pd.DataFrame
    # pd.read_csv(csv_path, sep=';', decimal=',', low_memory=False)

preprocess_dataset(df:pd.DataFrame) → dict
    # 1. Extract target (abandono_hash) before dropping
    # 2. Aggregate by dni_hash: mean for numeric, first for categorical
    # 3. Drop IDENTIFIER_COLS + LEAKAGE_COLS (minus target which was already extracted)
    # 4. Fill NaN: median for numeric, 'missing' for categorical
    # 5. LabelEncode categorical columns
    # 6. StandardScaler on all features
    # Returns {'X': ndarray, 'y': ndarray, 'feature_names': list,
    #          'scaler': StandardScaler, 'label_encoders': dict,
    #          'target_encoder': LabelEncoder}

train_and_compare(preprocessed:dict) → dict
    # 80/20 stratified train/test split
    # Train: LogisticRegression(max_iter=1000), DecisionTreeClassifier(max_depth=10),
    #        RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
    # For each model compute: accuracy, precision, recall, f1, roc_auc, confusion_matrix
    # Returns {'models': [{'name':str,'accuracy':float,'precision':float,
    #           'recall':float,'f1':float,'roc_auc':float,
    #           'confusion_matrix':list(2x2)},...],
    #          'best_model_name':str, 'best_model_index':int,
    #          'best_model_object':model, 'feature_names':list,
    #          'scaler':obj, 'label_encoders':dict, 'target_encoder':obj,
    #          'X_test':arr, 'y_test':arr, 'y_pred_best':arr}

save_model(results:dict, save_dir='models') → str (path)
    # joblib.dump a dict with model, scaler, feature_names, label_encoders, target_encoder

load_model(model_dir='models') → dict|None
    # Returns {'model':obj,'scaler':obj,'feature_names':list,
    #          'label_encoders':dict,'target_encoder':obj} or None

predict_single(model_artifacts:dict, feature_values:dict) → dict
    # Returns {'predicted_class':'A'|'B', 'class_label':'Dropout'|'Non-Dropout',
    #          'dropout_probability':float, 'non_dropout_probability':float,
    #          'risk_level':'High'|'Medium'|'Low',
    #          'top_features':list of (name,importance) tuples}
    # risk: prob>=0.7→High, >=0.4→Medium, else Low

predict_bulk(model_artifacts:dict, df:pd.DataFrame) → list[dict]
    # Same as predict_single but for multiple rows
```

---

## 4. Forecasting Functions (forecasting.py)

```
compute_yearly_stats(csv_path:str) → list[dict]
    # Read CSV, group by anyo_ingreso, count abandono_hash A vs B per year
    # Returns [{'year':int,'total':int,'dropout':int,'non_dropout':int,'rate':float},...]

forecast_next_year(yearly_stats:list) → dict|None
    # If >=3 years: use numpy polyfit (degree=1) to project next year
    # Returns {'next_year':int,'predicted_total':int,'predicted_dropout':int,
    #          'predicted_rate':float} or None
```

---

## 5. Flask Routes (app.py)

SECRET_KEY = 'studentguard-secret-key-2024'
Default dataset path: r'c:\Users\asus\Downloads\dataset_2021_hash\dataset_2021_hash.csv'

### Route → Template → Variables

| Route | Method | Template | Key Variables |
|-------|--------|----------|---------------|
| /login | GET/POST | login.html | (flash messages) |
| /logout | GET | redirect→/login | - |
| /dashboard | GET | dashboard.html | stats, dept_stats, semester_stats, year_stats, recent_students, high_risk |
| /admission | GET/POST | admission.html | departments, courses |
| /admission/import | POST | redirect→/admission | flash |
| /students | GET | students.html | students, departments, years, search, dept_filter, year_filter |
| /students/int:id | GET | student_profile.html | student, records, predictions |
| /students/int:id/edit | POST | redirect→student profile | flash |
| /students/int:id/delete | POST | redirect→/students | flash |
| /students/int:id/academic | POST | redirect→student profile | flash |
| /train | GET/POST | train_model.html | model_info, results (None on GET) |
| /predict | GET/POST | prediction.html or prediction_result.html | features, model_ready / result |
| /bulk-predict | GET/POST | bulk_prediction.html | results, errors, download_file (all None on GET) |
| /reports | GET | reports.html | report_types, report_data, report_type |
| /reports/generate | POST | reports.html | report_types, report_data, report_type |
| /reports/download/type | GET | CSV file response | - |
| /comparison | GET | comparison.html | class_dist, model_metrics, model_info |
| /forecast | GET | forecast.html | yearly_stats, forecast, sufficient_data, disclaimer |
| /settings | GET | settings.html | model_info, db_stats, dataset_loaded |
| /settings/reset-model | POST | redirect→/settings | flash |

### Key app.py requirements:
- login_required decorator using session['logged_in']
- Auto-create directories: uploads/, models/, outputs/, instance/
- Departments list: ['Computer Science','Electronics','Mechanical','Civil','Electrical','Information Technology','Chemical','Biotechnology']
- Courses list: ['B.Tech','M.Tech','B.Sc','M.Sc','BCA','MCA','B.Com','M.Com','BA','MA']

---

## 6. Design System

### Colors
- Sidebar bg: #1a1f36
- Sidebar hover/active: #4e73df
- Page bg: #f8f9fc
- Card bg: #ffffff
- Primary: #4e73df
- Success: #1cc88a
- Warning: #f6c23e
- Danger: #e74a3b
- Info: #36b9cc
- Text dark: #2d3436
- Text muted: #858796

### Typography
- Font family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif
- Google Fonts: https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap

### Components
- Cards: border-radius 12px, box-shadow 0 2px 10px rgba(0,0,0,0.08), white bg, padding 24px
- Buttons: border-radius 8px, padding 10px 20px, smooth transitions
- Tables: striped rows, hover highlight, rounded container
- Sidebar: fixed left, width 260px, height 100vh, dark navy, z-index 1000
- Topbar: fixed top, height 60px, white bg, left offset 260px, shadow
- Content: margin-left 260px, margin-top 60px, padding 24px

### External CDN Libraries
- Chart.js: https://cdn.jsdelivr.net/npm/chart.js
- Font Awesome 6: https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css
- Google Fonts Inter

---

## 7. base.html Sidebar Navigation

10 items, each with Font Awesome icon:
1. Dashboard → fa-tachometer-alt → /dashboard
2. Admission & Data → fa-user-plus → /admission
3. Student Management → fa-users → /students
4. Train ML Model → fa-brain → /train
5. Student Prediction → fa-chart-line → /predict
6. Bulk Prediction → fa-upload → /bulk-predict
7. Reports & Analytics → fa-file-alt → /reports
8. Class A vs B → fa-balance-scale → /comparison
9. Next Year Forecast → fa-calendar-alt → /forecast
10. Settings → fa-cog → /settings

Highlight active item using request.path.

Topbar: page title on left, "Logout" button on right.
Content: `{% block content %}{% endblock %}`
Flash messages: render with appropriate alert styling.

---

## 8. Improvement Suggestions (prediction results)

Display these as "Recommended Support Actions" (NOT confirmed reasons):
1. 📋 Attendance improvement plan
2. 🧠 Academic counselling sessions
3. 📚 Extra classes / tutorial sessions
4. 👨‍🏫 Faculty mentor assignment
5. 💰 Scholarship & financial aid information
6. 📊 Monthly progress monitoring

---

## 9. Disclaimers

**Dataset disclaimer** (show on dashboard, train page, settings):
"This application uses a prototype dataset from a Spanish university (hashed/anonymized). It is intended for demonstration purposes only and has NOT been validated for Indian college students or any specific institution."

**Forecast disclaimer** (when insufficient data):
"Reliable forecasting requires multiple years of actual institutional data. The current dataset may not provide sufficient temporal coverage for accurate year-over-year projections."
