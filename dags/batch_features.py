from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import boto3
from airflow import DAG
from airflow.decorators import task
from airflow.hooks.base import BaseHook
from airflow.models import Variable
from airflow.providers.postgres.hooks.postgres import PostgresHook
from botocore.exceptions import ClientError

from calculate_batch_features import (
    build_batch_features,
    load_source_tables,
    save_features,
    upload_features_to_s3,
)


DAG_ID = 'batch_features'

POSTGRES_CONN_ID = 'ecommerce_db'
S3_CONN_ID = 's3_features'

RUN_DATE_VARIABLE = 'batch_features_run_date'
CUSTOMER_CUTOFF_DATE_VARIABLE = 'batch_features_customer_cutoff_date'

DEFAULT_SOURCE_SCHEMA = 'public'
DEFAULT_OUTPUT_DIR = '/tmp/batch_features'

DAG_DOC_MD = """
## batch_features

DAG рассчитывает batch-признаки для пользователей NorthCart на дату среза `run_date`.

### Параметры

Дата среза берётся из Airflow Variable:

`batch_features_run_date`

Формат значения:

`YYYY-MM-DD`

Например:

`2025-09-01`

Дата фиксации пользовательской когорты берётся из Airflow Variable:

`batch_features_customer_cutoff_date`

Формат значения:

`YYYY-MM-DD`

Например:

`2025-09-01`

### Источники данных

DAG читает исходные таблицы из PostgreSQL через Airflow Connection:

`ecommerce_db`

Используются таблицы:

- `customers`
- `sessions`
- `events`
- `orders`

### Результат

Результат сохраняется в S3 через Airflow Connection:

`s3_features`

Путь сохранения:

`run_date={run_date}/batch_features.csv`

Например:

`run_date=2025-09-01/batch_features.csv`

### Особенности

Одна и та же логика расчёта используется для исторических и инференсных срезов.
Меняется значение `run_date`, а набор пользователей фиксируется через
`batch_features_customer_cutoff_date`.
"""


def get_date_variable(variable_name: str) -> str:
    """
    Возвращает дату из Airflow Variable и проверяет формат YYYY-MM-DD.
    """
    value = Variable.get(
        variable_name,
        default_var=None
    )

    if not value:
        raise ValueError(
            f"Airflow Variable '{variable_name}' is not set. "
            "Set it via Admin -> Variables before running the DAG."
        )

    try:
        datetime.strptime(value, '%Y-%m-%d')
    except ValueError as error:
        raise ValueError(
            f"Airflow Variable '{variable_name}' must have format YYYY-MM-DD. "
            f"Current value: {value}"
        ) from error

    return value


def get_postgres_uri() -> str:
    """
    Возвращает URI подключения к PostgreSQL из Airflow Connection.
    """
    hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)
    return hook.get_uri()


def get_s3_client_and_bucket() -> Tuple[Any, str]:
    """
    Создаёт S3-клиент и возвращает bucket из Airflow Connection extra.
    """
    connection = BaseHook.get_connection(S3_CONN_ID)
    extras = connection.extra_dejson

    bucket = extras.get('bucket')

    if not bucket:
        raise ValueError(
            f"Missing required 'bucket' in extras for connection '{S3_CONN_ID}'"
        )

    client = boto3.client(
        's3',
        aws_access_key_id=extras.get('aws_access_key_id'),
        aws_secret_access_key=extras.get('aws_secret_access_key'),
        endpoint_url=extras.get('endpoint_url'),
    )

    return client, bucket


with DAG(
    dag_id=DAG_ID,
    schedule=None,
    start_date=datetime(2025, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=['batch-features'],
    doc_md=DAG_DOC_MD,
) as dag:

    @task(task_id='build_and_upload_features')
    def build_and_upload_features() -> Dict[str, Union[str, int]]:
        """
        Считывает параметры, считает batch-признаки и загружает результат в S3.
        """
        run_date = get_date_variable(RUN_DATE_VARIABLE)
        customer_cutoff_date = get_date_variable(CUSTOMER_CUTOFF_DATE_VARIABLE)

        database_uri = get_postgres_uri()

        source_tables = load_source_tables(
            database_uri=database_uri,
            schema=DEFAULT_SOURCE_SCHEMA,
        )

        features = build_batch_features(
            customers=source_tables['customers'],
            sessions=source_tables['sessions'],
            events=source_tables['events'],
            orders=source_tables['orders'],
            run_date=run_date,
            customer_cutoff_date=customer_cutoff_date,
        )

        local_path = (
            Path(DEFAULT_OUTPUT_DIR) /
            f'run_date={run_date}' /
            'batch_features.csv'
        )

        save_features(features, local_path)

        s3_client, s3_bucket = get_s3_client_and_bucket()
        s3_key = f'run_date={run_date}/batch_features.csv'

        try:
            s3_info = upload_features_to_s3(
                s3_client=s3_client,
                local_path=local_path,
                bucket=s3_bucket,
                s3_key=s3_key,
            )
        finally:
            if local_path.exists():
                local_path.unlink()

        return {
            'run_date': run_date,
            'customer_cutoff_date': customer_cutoff_date,
            'rows': len(features),
            's3_bucket': s3_info['s3_bucket'],
            's3_key': s3_info['s3_key'],
        }

    @task(task_id='validate_saved_result')
    def validate_saved_result(result_info: Dict[str, Union[str, int]]) -> None:
        """
        Проверяет, что файл с batch-признаками существует в S3 и не пустой.
        """
        if int(result_info['rows']) <= 0:
            raise ValueError('Saved feature file is empty')

        s3_client, _ = get_s3_client_and_bucket()

        s3_bucket = str(result_info['s3_bucket'])
        s3_key = str(result_info['s3_key'])

        try:
            metadata = s3_client.head_object(
                Bucket=s3_bucket,
                Key=s3_key,
            )
        except ClientError as error:
            error_code = error.response.get('Error', {}).get('Code')

            if error_code in {'404', 'NoSuchKey', 'NotFound'}:
                raise FileNotFoundError(
                    f'S3 object was not found: s3://{s3_bucket}/{s3_key}'
                ) from error

            raise

        if int(metadata.get('ContentLength', 0)) <= 0:
            raise ValueError(
                f'S3 object is empty: s3://{s3_bucket}/{s3_key}'
            )

    validate_saved_result(build_and_upload_features())