"""
forecasting.py — Year-wise dropout statistics and next-year forecasting.

Uses the raw dataset CSV to compute historical year-wise dropout rates
and a simple linear trend projection for the next academic year.
"""

import pandas as pd
import numpy as np


def compute_yearly_stats(csv_path):
    """
    Read the dataset and compute yearly dropout statistics.

    Parameters
    ----------
    csv_path : str
        Path to the dataset CSV (semicolon-delimited, comma decimal).

    Returns
    -------
    list[dict]
        Each dict has keys: year, total, dropout, non_dropout, rate.
        Sorted by year ascending.
    """
    try:
        df = pd.read_csv(csv_path, sep=';', decimal=',', low_memory=False,
                         usecols=['dni_hash', 'anyo_ingreso', 'abandono_hash'])
    except Exception:
        return []

    if 'anyo_ingreso' not in df.columns or 'abandono_hash' not in df.columns:
        return []

    # Convert anyo_ingreso — handles comma decimal like '2012,0'
    df['anyo_ingreso'] = pd.to_numeric(df['anyo_ingreso'], errors='coerce')
    df = df.dropna(subset=['anyo_ingreso', 'abandono_hash'])
    df['anyo_ingreso'] = df['anyo_ingreso'].astype(int)

    # De-duplicate to one row per student (take the first record)
    df_unique = df.drop_duplicates(subset='dni_hash', keep='first')

    # Group by year
    yearly = df_unique.groupby('anyo_ingreso').agg(
        total=('dni_hash', 'count'),
        dropout=('abandono_hash', lambda x: (x == 'A').sum()),
    ).reset_index()

    yearly = yearly.rename(columns={'anyo_ingreso': 'year'})
    yearly['non_dropout'] = yearly['total'] - yearly['dropout']
    yearly['rate'] = (yearly['dropout'] / yearly['total'] * 100).round(1)
    yearly = yearly.sort_values('year')

    return yearly.to_dict('records')


def forecast_next_year(yearly_stats):
    """
    Forecast next year's dropout numbers using linear trend projection.

    Parameters
    ----------
    yearly_stats : list[dict]
        Output of compute_yearly_stats().

    Returns
    -------
    dict or None
        Keys: next_year, predicted_total, predicted_dropout, predicted_rate.
        Returns None if fewer than 3 data points.
    """
    if not yearly_stats or len(yearly_stats) < 3:
        return None

    years = np.array([s['year'] for s in yearly_stats], dtype=float)
    totals = np.array([s['total'] for s in yearly_stats], dtype=float)
    dropouts = np.array([s['dropout'] for s in yearly_stats], dtype=float)

    next_year = int(years.max()) + 1

    # Linear fit for totals
    try:
        coeffs_total = np.polyfit(years, totals, 1)
        predicted_total = max(int(round(np.polyval(coeffs_total, next_year))), 0)
    except Exception:
        predicted_total = int(round(totals.mean()))

    # Linear fit for dropouts
    try:
        coeffs_dropout = np.polyfit(years, dropouts, 1)
        predicted_dropout = max(int(round(np.polyval(coeffs_dropout, next_year))), 0)
    except Exception:
        predicted_dropout = int(round(dropouts.mean()))

    # Ensure dropout doesn't exceed total
    if predicted_dropout > predicted_total:
        predicted_dropout = predicted_total

    predicted_rate = round((predicted_dropout / predicted_total * 100), 1) if predicted_total > 0 else 0.0

    return {
        'next_year': next_year,
        'predicted_total': predicted_total,
        'predicted_dropout': predicted_dropout,
        'predicted_rate': predicted_rate,
    }
