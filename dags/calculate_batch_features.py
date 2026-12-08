from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine


FINAL_COLUMNS = [
    'customer_id',
    'run_date',

    'page_view_7d',
    'page_view_30d',

    'add_to_cart_7d',
    'add_to_cart_30d',

    'view_to_cart_conv_7d',
    'view_to_cart_conv_30d',

    'cart_to_purchase_conv_7d',
    'cart_to_purchase_conv_30d',

    'unique_products_7d',
    'unique_products_30d',

    'avg_session_duration_sec_30d',

    'sessions_count_7d',
    'sessions_count_30d',

    'days_since_last_purchase',

    'orders_count_30d',
    'total_usd_sum_30d',
    'total_usd_avg_30d',
]


def load_source_tables(database_uri, schema='public'):
    """
    Загружает исходные таблицы из PostgreSQL.

    Parameters
    ----------
    database_uri : str
        URI подключения к PostgreSQL.
    schema : str
        Схема, в которой лежат таблицы.

    Returns
    -------
    dict
        Словарь с датафреймами customers, sessions, events, orders.
    """
    engine = create_engine(database_uri)
    connection = engine.raw_connection()

    try:
        customers = pd.read_sql(
            f'SELECT * FROM {schema}.customers;',
            connection
        )
        sessions = pd.read_sql(
            f'SELECT * FROM {schema}.sessions;',
            connection
        )
        events = pd.read_sql(
            f'SELECT * FROM {schema}.events;',
            connection
        )
        orders = pd.read_sql(
            f'SELECT * FROM {schema}.orders;',
            connection
        )
    finally:
        connection.close()
        engine.dispose()

    return {
        'customers': customers,
        'sessions': sessions,
        'events': events,
        'orders': orders,
    }


def preprocess_tables(customers, sessions, events, orders):
    """
    Выполняет предобработку исходных таблиц перед расчётом признаков.

    Основные действия:
    - приводит временные поля к datetime;
    - удаляет строки с невалидными датами;
    - удаляет дубликаты по ключам;
    - приводит total_usd к числовому типу.
    """
    customers = customers.copy()
    sessions = sessions.copy()
    events = events.copy()
    orders = orders.copy()

    customers['signup_date'] = pd.to_datetime(
        customers['signup_date'],
        errors='coerce'
    )

    sessions['start_time'] = pd.to_datetime(
        sessions['start_time'],
        errors='coerce'
    )

    events['timestamp'] = pd.to_datetime(
        events['timestamp'],
        errors='coerce'
    )

    orders['order_time'] = pd.to_datetime(
        orders['order_time'],
        errors='coerce'
    )

    customers = customers.dropna(subset=['signup_date'])
    sessions = sessions.dropna(subset=['start_time'])
    events = events.dropna(subset=['timestamp'])
    orders = orders.dropna(subset=['order_time'])

    customers = customers.drop_duplicates(subset=['customer_id'])
    sessions = sessions.drop_duplicates(subset=['session_id'])
    events = events.drop_duplicates(subset=['event_id'])
    orders = orders.drop_duplicates(subset=['order_id'])

    orders['total_usd'] = pd.to_numeric(
        orders['total_usd'],
        errors='coerce'
    ).fillna(0.0)

    return customers, sessions, events, orders


def add_customer_id_to_events(events, sessions):
    """
    Добавляет customer_id в таблицу событий через связь
    events.session_id -> sessions.session_id.
    """
    events_with_customers = events.merge(
        sessions[['session_id', 'customer_id']],
        on='session_id',
        how='left'
    )

    events_with_customers = events_with_customers.dropna(
        subset=['customer_id']
    )

    return events_with_customers


def make_event_features(events_window, suffix):
    """
    Рассчитывает событийные признаки за указанное окно.
    """
    result_columns = [
        'customer_id',
        f'page_view_{suffix}',
        f'add_to_cart_{suffix}',
        f'view_to_cart_conv_{suffix}',
        f'cart_to_purchase_conv_{suffix}',
        f'unique_products_{suffix}',
    ]

    if len(events_window) == 0:
        return pd.DataFrame(columns=result_columns)

    event_counts = (
        events_window
        .groupby(['customer_id', 'event_type'])
        .agg(events_count=('event_id', 'count'))
        .reset_index()
        .pivot_table(
            index='customer_id',
            columns='event_type',
            values='events_count',
            fill_value=0
        )
        .reset_index()
    )

    needed_event_cols = ['page_view', 'add_to_cart', 'purchase']

    for col in needed_event_cols:
        if col not in event_counts.columns:
            event_counts[col] = 0

    event_counts = event_counts[
        ['customer_id', 'page_view', 'add_to_cart', 'purchase']
    ].copy()

    event_counts[['page_view', 'add_to_cart', 'purchase']] = (
        event_counts[['page_view', 'add_to_cart', 'purchase']]
        .astype(int)
    )

    event_counts = event_counts.rename(columns={
        'page_view': f'page_view_{suffix}',
        'add_to_cart': f'add_to_cart_{suffix}',
        'purchase': f'purchase_{suffix}',
    })

    product_features = (
        events_window[events_window['product_id'].notna()]
        .groupby('customer_id')
        .agg(**{f'unique_products_{suffix}': ('product_id', 'nunique')})
        .reset_index()
    )

    result = event_counts.merge(
        product_features,
        on='customer_id',
        how='left'
    )

    result[f'unique_products_{suffix}'] = (
        result[f'unique_products_{suffix}']
        .fillna(0)
        .astype(int)
    )

    result[f'view_to_cart_conv_{suffix}'] = np.where(
        result[f'page_view_{suffix}'] > 0,
        result[f'add_to_cart_{suffix}'] / result[f'page_view_{suffix}'],
        0.0
    )

    result[f'cart_to_purchase_conv_{suffix}'] = np.where(
        result[f'add_to_cart_{suffix}'] > 0,
        result[f'purchase_{suffix}'] / result[f'add_to_cart_{suffix}'],
        0.0
    )

    result = result.drop(columns=[f'purchase_{suffix}'])

    return result[result_columns]


def add_event_window_features(features, events_7d, events_30d):
    """
    Добавляет признаки по событиям за окна 7 и 30 дней.
    """
    event_features_7d = make_event_features(events_7d, '7d')
    event_features_30d = make_event_features(events_30d, '30d')

    features = features.merge(
        event_features_7d,
        on='customer_id',
        how='left'
    )

    features = features.merge(
        event_features_30d,
        on='customer_id',
        how='left'
    )

    return features


def add_session_features(features, sessions_7d, sessions_30d, events_30d):
    """
    Добавляет признаки по сессиям:
    - количество сессий за 7 дней;
    - количество сессий за 30 дней;
    - среднюю длину сессии за 30 дней.
    """
    sessions_count_7d = (
        sessions_7d
        .groupby('customer_id')
        .agg(sessions_count_7d=('session_id', 'nunique'))
        .reset_index()
    )

    sessions_count_30d = (
        sessions_30d
        .groupby('customer_id')
        .agg(sessions_count_30d=('session_id', 'nunique'))
        .reset_index()
    )

    features = features.merge(
        sessions_count_7d,
        on='customer_id',
        how='left'
    )

    features = features.merge(
        sessions_count_30d,
        on='customer_id',
        how='left'
    )

    session_last_event = (
        events_30d
        .groupby('session_id')
        .agg(last_event_time=('timestamp', 'max'))
        .reset_index()
    )

    sessions_duration_30d = sessions_30d[
        ['session_id', 'customer_id', 'start_time']
    ].merge(
        session_last_event,
        on='session_id',
        how='left'
    )

    sessions_duration_30d['session_duration_sec'] = (
        sessions_duration_30d['last_event_time'] -
        sessions_duration_30d['start_time']
    ).dt.total_seconds()

    sessions_duration_30d['session_duration_sec'] = (
        sessions_duration_30d['session_duration_sec']
        .fillna(0)
        .clip(lower=0)
    )

    avg_session_duration_30d = (
        sessions_duration_30d
        .groupby('customer_id')
        .agg(avg_session_duration_sec_30d=('session_duration_sec', 'mean'))
        .reset_index()
    )

    features = features.merge(
        avg_session_duration_30d,
        on='customer_id',
        how='left'
    )

    return features


def add_order_features(features, orders_before_run_date, orders_30d, run_date):
    """
    Добавляет признаки по заказам:
    - количество заказов за 30 дней;
    - сумму total_usd за 30 дней;
    - средний total_usd за 30 дней;
    - число дней с последней покупки до run_date.
    """
    orders_features_30d = (
        orders_30d
        .groupby('customer_id')
        .agg(
            orders_count_30d=('order_id', 'nunique'),
            total_usd_sum_30d=('total_usd', 'sum'),
            total_usd_avg_30d=('total_usd', 'mean')
        )
        .reset_index()
    )

    features = features.merge(
        orders_features_30d,
        on='customer_id',
        how='left'
    )

    last_purchase = (
        orders_before_run_date
        .groupby('customer_id')
        .agg(last_purchase_time=('order_time', 'max'))
        .reset_index()
    )

    last_purchase['days_since_last_purchase'] = (
        run_date - last_purchase['last_purchase_time']
    ).dt.days

    last_purchase = last_purchase[
        ['customer_id', 'days_since_last_purchase']
    ]

    features = features.merge(
        last_purchase,
        on='customer_id',
        how='left'
    )

    return features


def fill_missing_values(features):
    """
    Заполняет пропуски по правилам задания.
    """
    zero_fill_columns = [
        'page_view_7d',
        'add_to_cart_7d',
        'view_to_cart_conv_7d',
        'cart_to_purchase_conv_7d',
        'unique_products_7d',

        'page_view_30d',
        'add_to_cart_30d',
        'view_to_cart_conv_30d',
        'cart_to_purchase_conv_30d',
        'unique_products_30d',

        'sessions_count_7d',
        'sessions_count_30d',
        'avg_session_duration_sec_30d',

        'orders_count_30d',
        'total_usd_sum_30d',
        'total_usd_avg_30d',
    ]

    features[zero_fill_columns] = features[zero_fill_columns].fillna(0)

    features['days_since_last_purchase'] = (
        features['days_since_last_purchase']
        .fillna(-1)
    )

    int_columns = [
        'page_view_7d',
        'add_to_cart_7d',
        'unique_products_7d',
        'page_view_30d',
        'add_to_cart_30d',
        'unique_products_30d',
        'sessions_count_7d',
        'sessions_count_30d',
        'orders_count_30d',
        'days_since_last_purchase',
    ]

    features[int_columns] = features[int_columns].astype(int)

    return features


def validate_features(features):
    """
    Выполняет базовые проверки итоговой таблицы признаков.
    """
    missing_columns = set(FINAL_COLUMNS) - set(features.columns)

    if missing_columns:
        raise ValueError(f'Missing columns in features: {missing_columns}')

    if list(features.columns) != FINAL_COLUMNS:
        raise ValueError('Column order does not match FINAL_COLUMNS')

    duplicated_rows = features[['customer_id', 'run_date']].duplicated().sum()

    if duplicated_rows > 0:
        raise ValueError(
            f'Features contain duplicated customer_id + run_date rows: {duplicated_rows}'
        )

    missing_values = features.isna().sum().sum()

    if missing_values > 0:
        raise ValueError(f'Features contain missing values: {missing_values}')

    if len(features) == 0:
        raise ValueError('Features dataframe is empty')


def build_batch_features(
    customers,
    sessions,
    events,
    orders,
    run_date,
    customer_cutoff_date=None
):
    """
    Собирает итоговую таблицу batch-признаков для одной даты run_date.

    Parameters
    ----------
    customers, sessions, events, orders : pd.DataFrame
        Исходные таблицы.
    run_date : str or datetime-like
        Дата среза, относительно которой считаются признаки.
    customer_cutoff_date : str or datetime-like, optional
        Дата фиксации пользовательской когорты.
        Если не задана, используется run_date.
        Это позволяет считать разные срезы на одном и том же наборе customer_id.
    """
    run_date = pd.Timestamp(run_date)

    if customer_cutoff_date is None:
        customer_cutoff_date = run_date
    else:
        customer_cutoff_date = pd.Timestamp(customer_cutoff_date)

    start_7d = run_date - pd.Timedelta(days=7)
    start_30d = run_date - pd.Timedelta(days=30)

    customers, sessions, events, orders = preprocess_tables(
        customers,
        sessions,
        events,
        orders
    )

    customers_base = customers[
        customers['signup_date'] < customer_cutoff_date
    ].copy()

    sessions_before_run_date = sessions[
        sessions['start_time'] < run_date
    ].copy()

    events_before_run_date = events[
        events['timestamp'] < run_date
    ].copy()

    orders_before_run_date = orders[
        orders['order_time'] < run_date
    ].copy()

    events_before_run_date = add_customer_id_to_events(
        events_before_run_date,
        sessions_before_run_date
    )

    base_customer_ids = customers_base['customer_id'].drop_duplicates()

    sessions_before_run_date = sessions_before_run_date[
        sessions_before_run_date['customer_id'].isin(base_customer_ids)
    ].copy()

    events_before_run_date = events_before_run_date[
        events_before_run_date['customer_id'].isin(base_customer_ids)
    ].copy()

    orders_before_run_date = orders_before_run_date[
        orders_before_run_date['customer_id'].isin(base_customer_ids)
    ].copy()

    events_7d = events_before_run_date[
        events_before_run_date['timestamp'] >= start_7d
    ].copy()

    events_30d = events_before_run_date[
        events_before_run_date['timestamp'] >= start_30d
    ].copy()

    sessions_7d = sessions_before_run_date[
        sessions_before_run_date['start_time'] >= start_7d
    ].copy()

    sessions_30d = sessions_before_run_date[
        sessions_before_run_date['start_time'] >= start_30d
    ].copy()

    orders_30d = orders_before_run_date[
        orders_before_run_date['order_time'] >= start_30d
    ].copy()

    features = customers_base[
        ['customer_id']
    ].drop_duplicates().copy()

    features['run_date'] = run_date

    features = add_event_window_features(
        features,
        events_7d,
        events_30d
    )

    features = add_session_features(
        features,
        sessions_7d,
        sessions_30d,
        events_30d
    )

    features = add_order_features(
        features,
        orders_before_run_date,
        orders_30d,
        run_date
    )

    features = fill_missing_values(features)

    features = features[FINAL_COLUMNS].copy()

    validate_features(features)

    return features


def save_features(features, output_path):
    """
    Сохраняет рассчитанные признаки в CSV.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    features.to_csv(output_path, index=False)

    return output_path


def upload_features_to_s3(s3_client, local_path, bucket, s3_key):
    """
    Загружает локальный CSV-файл с признаками в S3.
    """
    s3_client.upload_file(
        str(local_path),
        bucket,
        s3_key
    )

    return {
        's3_bucket': bucket,
        's3_key': s3_key,
    }