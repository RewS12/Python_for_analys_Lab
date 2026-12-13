# Python для анализа данных

| Работа | Что проверяется |
|---|---|
| [1. Продвинутый NumPy](labs/01_numpy.ipynb) | Точность float, индексация, доступ к памяти, разреженные матрицы и замер Python/Cython |
| [2. NumPy и pandas](labs/02_numpy_pandas.ipynb) | Маски, обработка массива по частям, плотность CSR, пропуски в зарплатах и выплаты по отделам |
| [3. Заказы и хранение](labs/03_orders_storage.ipynb) | Выручка с учётом скидок, дубли заказов, календарные признаки и сравнение CSV, JSON, Parquet, HDF5 |
| [4. Базы данных](labs/04_databases.ipynb) | Запросы SQLite и SQLAlchemy, Excel, порционное чтение, индекс, DuckDB и ETL |
| [5. Apache Arrow и большие данные](labs/05_arrow.ipynb) | Типы Arrow, поток IPC, фильтры Parquet и сравнение pandas, Arrow, Dask и Modin на пяти миллионах строк |

## Запуск

Команды для Windows PowerShell, Python 3.12. Для первой работы нужен компилятор C, например MSVC из Visual Studio Build Tools.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m jupyterlab
~~~

Откройте блокнот из папки labs и выполните ячейки сверху вниз. Для запуска первой работы из терминала:

~~~powershell
.\.venv\Scripts\python setup.py build_ext --inplace
.\.venv\Scripts\python lab1_numpy.py
~~~

## Данные и результаты

Условия и исходные учебные данные для заказов, школ и студентов взяты из [репозитория Sleshuur](https://github.com/Sleshuur/python-data-analysis-lab). Синтетические таблицы создаются при запуске. Четвёртая работа дополняет рабочую копию базы студентов.

В [папке результатов](labs/results) находятся очищенные заказы, сравнение форматов и таблица студентов с автомобилями. Время операций зависит от компьютера и файлового кэша. Временные базы, массивы и крупные Parquet-файлы создаются в labs/work. В пятой работе Modin запускает локальный процесс Dask с лимитом памяти 900 МиБ.
