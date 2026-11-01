# Предсказание категории товара

Проект классифицирует карточки товаров по `category_ind`. Источники данных — `data/train.parquet.snappy`, `data/test.parquet.snappy`; справочник иерархии — `tree.csv`.

## [Ссылка на презентацию](https://docs.google.com/presentation/d/1mMe-i7YxwkKbCZMUOM2ykE8jnGeqHMMTj3iImIySxEE/edit?usp=sharing)

## Структура проекта

- `preprocess.py` — общая загрузка, нормализация текстовых полей и извлечение признаков из URL.
- `EDA_final.ipynb` — анализ категорий, качества данных и возможных пересечений выборок.
- `baseline.ipynb` — TF-IDF по host и пути URL; обучает baseline и сохраняет его bundle.
- `best.ipynb` — RuBERT + CLIP + MLP и блендинг с TF-IDF baseline.
- `mlflow_utils.py` - небольшая обертка над mlflow для экспериментов
- `mlflow_docker` - создание локального mlflow сервера для отслеживания экспериментов
- `info_mlflow.txt` - информация о контейнере S3
- `.env.example` - пример файла .env для записи личных переменных

## Запуск моделей

```bash
uv sync
cp .env.example .env
# заполните своим S3-конфигом файл .env, затем:
cd mlflow_docker
# заполните этот каталог своим S3-конфигом в mlflow_docker/.env, затем:
docker compose up --build -d
```

Предварительно паркеты данных загрузить в папку data

`mlflow_docker/.env` должен содержать `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `S3_ENDPOINT_URL`, `MLFLOW_BUCKET_NAME` и `MLFLOW_ARTIFACTS_PREFIX`. Compose поднимет сервер на `http://127.0.0.1:5001`, сохранит backend метаданные в `mlflow_docker/mlflow_data/` и направит артефакты в указанный S3 bucket/prefix. Корневой `.env` используется ноутбуками: задайте там `MLFLOW_TRACKING_URI=http://127.0.0.1:5001` и имя эксперимента. Перед запуском ноутбуков проверьте сервер командой `docker compose ps` и логи `docker compose logs -f mlflow_tracking_server`.

1. Откройте `baseline.ipynb` и выполните все ячейки. Он создаст `artifacts/baseline_bundle.pkl` и `artifacts/submission_base.csv`, а также залогирует baseline run: bundle, submission, параметры и validation macro-F1.
2. Откройте `best.ipynb` и выполните все ячейки. Ноутбук загрузит baseline bundle, подготовит признаки текста и изображений, настроит вес блендинга на validation и сохранит `artifacts/best_model.pkl`, `artifacts/best_probabilities.npz` и `artifacts/submission_best.csv`. MLflow run содержит baseline bundle как input, модельные артефакты, submission и метрики baseline/MLP/blend.

Submission также сохраняются под совместимыми прежними именами `submission_baseline.csv` и `submission_blend.csv`. В MLflow они публикуются как `submission/submission_base.csv` и `submission/submission_best.csv`.

В обоих ноутбуках по умолчанию `DEBUG_N = None` — используется весь набор. Для локальной проверки задайте одинаковое значение, например `40000`, в обоих ноутбуках. Результаты изображений и ruBert кэшируются в `cache/`
