# HW07 — OlistGuard: DVC, Feast, Optuna и MLflow

Реализация задания: DVC preprocess pipeline, Feast (Parquet FileSource + Redis),
Optuna с nested MLflow runs, Custom PyFunc и Model Registry alias `Champion`.

## 0. Требования

- Docker Desktop
- Python 3.11
- `uv`
- исходный каталог `common/` из предыдущего задания, содержащий
  `prepare_fraud_dataset.py` и данные OlistGuard.

Ожидаемая структура репозитория: `common/` и `hw07_mlflow_feast_dvc/`
расположены рядом. Если исходный `common/` лежит в другом месте, поправьте
пути в `dvc_pipeline/dvc.yaml` и `training/train_optuna.py`.

## 1. Установка и инфраструктура

Из корня этого проекта:

```bash
uv sync
docker compose up -d --build
docker compose ps
```

Адреса:
- MLflow: http://localhost:5000
- MinIO Console: http://localhost:9001 (minio_admin / minio_password)
- Redis: localhost:6379
- PostgreSQL: localhost:5432

ClickHouse из HW03 можно оставить запущенным. Изолированный ClickHouse:
`docker compose --profile with-local-ch up -d --build`.

## 2. Подготовка данных и DVC

Сначала выполните общий preprocessing, если он ещё не запускался:

```bash
cd ../common
uv sync
uv run python prepare_fraud_dataset.py
cd ../hw07_mlflow_feast_dvc
```

DVC pipeline использует `../common/prepare_fraud_dataset.py` и сохраняет train/test
Parquet в `dvc_pipeline/data/`:

```bash
cd dvc_pipeline
uv run dvc repro
uv run dvc status
```

Для удалённого DVC-кэша в MinIO:

```bash
AWS_ACCESS_KEY_ID=minio_admin AWS_SECRET_ACCESS_KEY=minio_password AWS_ENDPOINT_URL=http://localhost:9000 uv run dvc push
```

## 3. Feast Feature Store

Подготовьте Parquet для customer-level FeatureView. Скрипт ожидает
`customer_id` и timestamp в train parquet:

```bash
cd ..
uv run python feature_store/prepare_customer_features.py
cd feature_store
uv run feast apply
uv run feast materialize-incremental $(date -u +%Y-%m-%dT%H:%M:%S)
```

Проверить online store:

```bash
uv run python - <<'PY'
from feast import FeatureStore
store = FeatureStore(repo_path="feature_store")
rows = store.get_online_features(
    features=[
        "customer_activity_features:prior_orders_last_7d",
        "customer_activity_features:avg_payment_value",
        "customer_activity_features:max_installments_hist",
        "customer_activity_features:credit_card_ratio",
    ],
    entity_rows=[{"customer_id": "REPLACE_WITH_CUSTOMER_ID"}],
).to_dict()
print(rows)
PY
```

Вставьте реальный `customer_id` из `feature_store/data/customer_features.parquet`.
Feast online serving отдаёт признаки; модельный PyFunc принимает уже собранный
feature DataFrame и сам Feast не вызывает.

## 4. Optuna + MLflow

Из корня проекта после запуска MLflow:

```bash
uv run python training/train_optuna.py
```

Можно задать число trials: `N_TRIALS=10 uv run python training/train_optuna.py`.
Каждый trial создаёт nested MLflow run и логирует `depth`, `learning_rate`,
`l2_leaf_reg`, fold PR-AUC и итоговый `val_pr_auc`. Родительский run содержит
лучшую метрику и два артефакта: CatBoost и Custom PyFunc (`model`).

## 5. Registry и Champion

Скопируйте `run_id` родительского запуска из консоли или MLflow UI:

```bash
uv run python training/promote_model.py <PARENT_RUN_ID>
```

Загрузка Champion:

```bash
uv run python - <<'PY'
import mlflow.pyfunc
model = mlflow.pyfunc.load_model("models:/OlistGuard_FraudClassifier@Champion")
print(model.predict(...))  # передайте DataFrame с теми же feature columns, что при обучении
PY
```

## 6. Тесты

```bash
uv run pytest tests/ -v
```

HPO-тест использует маленький локальный датасет и SQLite MLflow backend, не требует
запущенных Docker-сервисов. Для Feast materialization и полного end-to-end запуска
нужны реальные данные из `common/` и работающий Redis.

## Примечание по данным

Скрипт подготовки customer features не генерирует фиктивные customer IDs или
timestamps. Если исходный `train_fraud.parquet` не содержит `customer_id` и дату
заказа, Feast materialization должна быть адаптирована к фактическому customer
dimension / order-level источнику из `common/` или ClickHouse. Остальные части
задания остаются независимыми.
