"""
ml_engine.py — Machine Learning training, evaluation, and prediction engine.

Handles the full pipeline: load → preprocess → aggregate by student →
train 3 classifiers → compare → save/load model → predict.
"""

import os
import warnings
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)

warnings.filterwarnings('ignore')

# ─── Columns to exclude ──────────────────────────────────

IDENTIFIER_COLS = [
    'dni_hash', 'tit_hash', 'asi_hash', 'grupos_por_tipocredito_hash',
    'campus_hash', 'nota10_hash', 'nota14_hash', 'estudios_p_hash',
    'estudios_m_hash', 'desplazado_hash', 'nota_asig_hash',
]

LEAKAGE_COLS = [
    'abandono_hash', 'baja_fecha', 'fecha_datos', 'caca', 'matricula_activa',
]

TARGET_COL = 'abandono_hash'


# ─── Load ─────────────────────────────────────────────────

def load_dataset(csv_path):
    """Load the CSV with semicolon delimiter and comma decimals."""
    df = pd.read_csv(csv_path, sep=';', decimal=',', low_memory=False)
    return df


# ─── Preprocess ───────────────────────────────────────────

def preprocess_dataset(df):
    """
    Full preprocessing pipeline:
    1. Extract target per student
    2. Aggregate multiple enrolment rows by student (mean numeric, first categorical)
    3. Drop identifiers and leakage columns
    4. Handle missing values
    5. Encode categoricals
    6. Scale features

    Returns dict with X, y, feature_names, scaler, label_encoders, target_encoder.
    """
    df = df.copy()

    # ── 1. Extract target before aggregation ──
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataset.")

    # Keep only rows where target is A or B
    df = df[df[TARGET_COL].isin(['A', 'B'])].copy()

    # Determine student-level target (mode per student)
    student_targets = (
        df.groupby('dni_hash')[TARGET_COL]
        .agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0])
        .reset_index()
    )
    student_targets.columns = ['dni_hash', 'target']

    # ── 2. Aggregate enrolment rows by student ──
    # Separate numeric and non-numeric columns
    cols_to_drop_before_agg = [c for c in IDENTIFIER_COLS + LEAKAGE_COLS if c in df.columns and c != 'dni_hash']
    df_features = df.drop(columns=cols_to_drop_before_agg, errors='ignore')

    numeric_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()
    if 'dni_hash' in numeric_cols:
        numeric_cols.remove('dni_hash')

    cat_cols = [c for c in df_features.columns if c not in numeric_cols and c != 'dni_hash']

    agg_dict = {}
    for c in numeric_cols:
        agg_dict[c] = 'mean'
    for c in cat_cols:
        agg_dict[c] = 'first'

    df_agg = df_features.groupby('dni_hash').agg(agg_dict).reset_index()

    # Merge targets
    df_agg = df_agg.merge(student_targets, on='dni_hash', how='inner')

    # Drop the student identifier
    df_agg = df_agg.drop(columns=['dni_hash'], errors='ignore')

    # ── 3. Separate target ──
    y_raw = df_agg['target'].values
    df_agg = df_agg.drop(columns=['target'], errors='ignore')

    # ── 4. Handle missing values ──
    # Re-identify column types after aggregation
    numeric_cols = df_agg.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df_agg.columns if c not in numeric_cols]

    # Fill numeric NaN with median
    for c in numeric_cols:
        median_val = df_agg[c].median()
        df_agg[c] = df_agg[c].fillna(median_val if pd.notna(median_val) else 0)

    # Fill categorical NaN with 'missing'
    for c in cat_cols:
        df_agg[c] = df_agg[c].fillna('missing').astype(str)

    # ── 5. Encode categoricals ──
    label_encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        df_agg[c] = le.fit_transform(df_agg[c])
        label_encoders[c] = le

    # Encode target
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y_raw)  # A=0, B=1

    feature_names = df_agg.columns.tolist()
    X = df_agg.values.astype(float)

    # Replace any remaining inf/nan
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # ── 6. Scale features ──
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return {
        'X': X,
        'y': y,
        'feature_names': feature_names,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'target_encoder': target_encoder,
    }


# ─── Train & Compare ─────────────────────────────────────

def train_and_compare(preprocessed):
    """
    Train Logistic Regression, Decision Tree, and Random Forest.
    Return detailed metrics and the best model (by F1 score).
    """
    X = preprocessed['X']
    y = preprocessed['y']
    feature_names = preprocessed['feature_names']
    scaler = preprocessed['scaler']
    label_encoders = preprocessed['label_encoders']
    target_encoder = preprocessed['target_encoder']

    # 80/20 stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    classifiers = [
        ('Logistic Regression', LogisticRegression(max_iter=1000, random_state=42)),
        ('Decision Tree', DecisionTreeClassifier(max_depth=10, random_state=42)),
        ('Random Forest', RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)),
    ]

    model_results = []
    best_f1 = -1
    best_idx = 0
    best_model_obj = None

    for i, (name, clf) in enumerate(classifiers):
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        # Probabilities for ROC AUC
        if hasattr(clf, 'predict_proba'):
            y_proba = clf.predict_proba(X_test)
            if y_proba.shape[1] == 2:
                auc = roc_auc_score(y_test, y_proba[:, 1])
            else:
                auc = roc_auc_score(y_test, y_proba, multi_class='ovr')
        else:
            auc = 0.0

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='binary', zero_division=0)
        rec = recall_score(y_test, y_pred, average='binary', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='binary', zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()

        model_results.append({
            'name': name,
            'accuracy': round(acc, 4),
            'precision': round(prec, 4),
            'recall': round(rec, 4),
            'f1': round(f1, 4),
            'roc_auc': round(auc, 4),
            'confusion_matrix': cm,
        })

        if f1 > best_f1:
            best_f1 = f1
            best_idx = i
            best_model_obj = clf

    return {
        'models': model_results,
        'best_model_name': model_results[best_idx]['name'],
        'best_model_index': best_idx,
        'best_model_object': best_model_obj,
        'feature_names': feature_names,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'target_encoder': target_encoder,
        'X_test': X_test,
        'y_test': y_test,
    }


# ─── Save / Load ─────────────────────────────────────────

def save_model(results, save_dir='models'):
    """Save the best model and preprocessing artifacts to disk."""
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, 'best_model.joblib')

    artifacts = {
        'model': results['best_model_object'],
        'scaler': results['scaler'],
        'feature_names': results['feature_names'],
        'label_encoders': {k: v for k, v in results['label_encoders'].items()},
        'target_encoder': results['target_encoder'],
    }
    joblib.dump(artifacts, model_path)
    return model_path


def load_model(model_dir='models'):
    """Load a previously saved model. Returns dict or None."""
    model_path = os.path.join(model_dir, 'best_model.joblib')
    if not os.path.exists(model_path):
        return None
    try:
        artifacts = joblib.load(model_path)
        return artifacts
    except Exception:
        return None


# ─── Predict ──────────────────────────────────────────────

def _encode_feature_value(val, encoder):
    """Safely encode a categorical value using a fitted LabelEncoder."""
    str_val = 'missing' if pd.isna(val) or val is None or str(val).strip() == '' else str(val).strip()
    if str_val in encoder.classes_:
        return float(encoder.transform([str_val])[0])
    # Fallback to 'missing' if seen during training, else 0.0
    if 'missing' in encoder.classes_:
        return float(encoder.transform(['missing'])[0])
    return 0.0


def _encode_feature_series(series, encoder):
    """Safely encode a pandas Series using a fitted LabelEncoder."""
    class_to_idx = {cls: float(idx) for idx, cls in enumerate(encoder.classes_)}
    fallback = class_to_idx.get('missing', 0.0)
    cleaned = series.where(series.notna(), 'missing').astype(str).str.strip()
    cleaned = cleaned.replace('', 'missing')
    return cleaned.map(class_to_idx).fillna(fallback).values


def _get_label_encoders(model_artifacts):
    """Return label_encoders dict safely for both old and new artifacts."""
    return model_artifacts.get('label_encoders') or {}


def predict_single(model_artifacts, feature_values):
    """
    Predict dropout for a single student.

    Parameters
    ----------
    model_artifacts : dict
        Output of load_model().
    feature_values : dict
        Feature name → value mapping.

    Returns
    -------
    dict with predicted_class, class_label, dropout_probability,
    non_dropout_probability, risk_level, top_features.
    """
    model = model_artifacts['model']
    scaler = model_artifacts['scaler']
    feature_names = model_artifacts['feature_names']
    target_encoder = model_artifacts['target_encoder']
    label_encoders = _get_label_encoders(model_artifacts)

    # Build feature vector
    X = np.zeros((1, len(feature_names)))
    for i, fname in enumerate(feature_names):
        val = feature_values.get(fname, 0)
        if fname in label_encoders:
            X[0, i] = _encode_feature_value(val, label_encoders[fname])
        else:
            try:
                num = float(val)
                X[0, i] = 0.0 if np.isnan(num) or np.isinf(num) else num
            except (ValueError, TypeError):
                X[0, i] = 0.0

    # Scale
    X_scaled = scaler.transform(X)

    # Predict
    pred = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0]

    # Decode
    predicted_class = target_encoder.inverse_transform([pred])[0]
    class_label = 'Dropout' if predicted_class == 'A' else 'Non-Dropout'

    # Find index of each class
    classes = list(target_encoder.classes_)
    a_idx = classes.index('A') if 'A' in classes else 0
    b_idx = classes.index('B') if 'B' in classes else 1

    dropout_prob = float(proba[a_idx])
    non_dropout_prob = float(proba[b_idx])

    # Risk level
    if dropout_prob >= 0.7:
        risk_level = 'High'
    elif dropout_prob >= 0.4:
        risk_level = 'Medium'
    else:
        risk_level = 'Low'

    # Feature importance
    top_features = _get_top_features(model, feature_names, n=10)

    return {
        'predicted_class': predicted_class,
        'class_label': class_label,
        'dropout_probability': round(dropout_prob, 4),
        'non_dropout_probability': round(non_dropout_prob, 4),
        'risk_level': risk_level,
        'top_features': top_features,
    }


def predict_bulk(model_artifacts, df):
    """
    Predict dropout for multiple students from a DataFrame.

    Parameters
    ----------
    model_artifacts : dict
        Output of load_model().
    df : pd.DataFrame
        Must contain the model's feature columns.

    Returns
    -------
    list[dict]  — one prediction dict per row.
    """
    model = model_artifacts['model']
    scaler = model_artifacts['scaler']
    feature_names = model_artifacts['feature_names']
    target_encoder = model_artifacts['target_encoder']
    label_encoders = _get_label_encoders(model_artifacts)

    if df is None or len(df) == 0:
        raise ValueError("Uploaded file contains no data rows.")

    # Normalize column names by stripping whitespace for matching
    col_lookup = {str(c).strip(): c for c in df.columns}
    matched_features = [fname for fname in feature_names if fname in col_lookup]
    min_required = max(1, int(len(feature_names) * 0.1))

    if len(matched_features) < min_required:
        sample_expected = ', '.join(feature_names[:8])
        raise ValueError(
            f"Uploaded file format does not match the trained model. "
            f"Matched only {len(matched_features)} of {len(feature_names)} expected feature columns "
            f"(minimum required: {min_required}). "
            f"Expected columns include: {sample_expected}, ..."
        )

    # Build feature matrix
    X = np.zeros((len(df), len(feature_names)))
    for i, fname in enumerate(feature_names):
        if fname in col_lookup:
            raw_col = df[col_lookup[fname]]
            if fname in label_encoders:
                X[:, i] = _encode_feature_series(raw_col, label_encoders[fname])
            else:
                vals = pd.to_numeric(raw_col, errors='coerce').fillna(0).values
                X[:, i] = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)

    # Scale
    X_scaled = scaler.transform(X)

    # Predict
    preds = model.predict(X_scaled)
    probas = model.predict_proba(X_scaled)

    classes = list(target_encoder.classes_)
    a_idx = classes.index('A') if 'A' in classes else 0
    b_idx = classes.index('B') if 'B' in classes else 1

    results = []
    for i in range(len(preds)):
        predicted_class = target_encoder.inverse_transform([preds[i]])[0]
        class_label = 'Dropout' if predicted_class == 'A' else 'Non-Dropout'
        dp = float(probas[i][a_idx])
        ndp = float(probas[i][b_idx])

        if dp >= 0.7:
            risk = 'High'
        elif dp >= 0.4:
            risk = 'Medium'
        else:
            risk = 'Low'

        results.append({
            'predicted_class': predicted_class,
            'class_label': class_label,
            'dropout_probability': round(dp, 4),
            'non_dropout_probability': round(ndp, 4),
            'risk_level': risk,
            'matched_features': len(matched_features),
            'total_features': len(feature_names),
        })

    return results


# ─── Helpers ──────────────────────────────────────────────

def _get_top_features(model, feature_names, n=10):
    """Extract top-N important features from the trained model."""
    importances = None

    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0]) if model.coef_.ndim > 1 else np.abs(model.coef_)

    if importances is None or len(importances) == 0:
        return []

    # Sort descending
    indices = np.argsort(importances)[::-1][:n]
    top = []
    for idx in indices:
        if idx < len(feature_names):
            top.append((feature_names[idx], round(float(importances[idx]), 4)))
    return top
