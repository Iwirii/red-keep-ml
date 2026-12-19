# Запуск из терминала в папке с этим файлом:
# python -m streamlit run app.py
# Для остановки нажимаем Ctrl+C в терминале.
# Streamlit заново выполняет файл сверху вниз при каждом действии пользователя.

from pathlib import Path
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# __file__ указывает на app.py. Так мы найдем модель, даже если
# терминал открыли в другой папке. В Jupyter вместо этого берем Path.cwd().
folder = Path(__file__).resolve().parent
model_path = folder / "best_model.joblib"

# Подпись вкладки браузера и ширина страницы.
st.set_page_config(page_title="Прочность бетона", page_icon="🧱", layout="centered")

# Никогда не загружаем joblib от посетителя. Берем свой файл из ноутбука.
# Он содержит весь пайплайн, поэтому не придется запоминать медианы и скейлер.
if not model_path.exists():
    st.error("Сначала выполните раздел B ноутбука и положите best_model.joblib рядом с app.py.")
    st.stop()

model = joblib.load(model_path)
# Порядок колонок при предсказании должен быть таким же, как при обучении.
fields = list(model.feature_names_in_)
names = ["Цемент", "Доменный шлак", "Зола", "Вода", "Суперпластификатор",
         "Крупный заполнитель", "Мелкий заполнитель", "Возраст"]

# radio возвращает текст выбранного пункта. В зависимости от него
# выполняется только одна из двух веток if/else.
st.sidebar.title("Бетонная смесь")
page = st.sidebar.radio("Страница", ["Описание данных", "Прогноз по CSV"])
st.sidebar.caption("Демоэкзамен • вариант 13")

if page == "Описание данных":
    st.title("Наберёт ли бетон 35 МПа?")
    st.write("По составу смеси и возрасту образца модель оценивает, достигнет ли "
             "прочность при сжатии условного порога к дню испытания.")
    st.info("Класс 1 — не менее 35 МПа. Класс 0 — меньше 35 МПа. "
            "Это учебная задача. Для приёмки бетона нужны испытания.")
    st.subheader("Что должно быть в файле")
    st.write("Одна строка соответствует одному образцу. Фактическая прочность не нужна.")
    # Составляем таблицу из трех списков одной длины.
    schema = pd.DataFrame({"Колонка CSV": fields, "Что измеряем": names,
                           "Единица": ["кг/м³"] * 7 + ["сутки"]})
    st.dataframe(schema, hide_index=True, width="stretch")
    st.caption("Пустые ячейки модель заполнит медианами из обучающей выборки. "
               "Ноль у добавки означает, что её не использовали.")
    # Отдаем готовые байты. Файл примера формируется в ноутбуке.
    example = folder / "example.csv"
    if example.exists():
        st.download_button("Скачать пример CSV", example.read_bytes(), "example.csv", "text/csv")
    st.write("Для расчёта выберите «Прогноз по CSV» в меню слева.")

else:
    st.title("Прогноз по CSV")
    st.write("Загрузите example.csv или свой файл с теми же заголовками. "
             "Подойдут запятая и точка с запятой. Кодировка UTF-8.")
    uploaded = st.file_uploader("Файл с составами смесей", type=["csv"])

    # Пока файл не выбран, читать нечего. st.stop завершает только текущий проход.
    if uploaded is None:
        st.stop()

    # getvalue() дает байты. BytesIO позволяет pandas читать их как обычный файл.
    # sep=None просит pandas определить разделитель по первой строке.
    try:
        table = pd.read_csv(BytesIO(uploaded.getvalue()), sep=None,
                            engine="python", encoding="utf-8-sig")
    except (ValueError, UnicodeError, pd.errors.ParserError):
        st.error("Не удалось прочитать CSV. Проверьте кодировку и разделитель.")
        st.stop()

    table.columns = table.columns.str.strip()
    missing = [col for col in fields if col not in table.columns]
    if missing:
        st.error("Нет обязательных столбцов — " + ", ".join(missing))
        st.stop()
    if table.empty or table.columns.duplicated().any():
        st.error("Нужны строки с данными и уникальные названия колонок.")
        st.stop()

    # Дополнительные поля, например номер образца, оставим в ответе.
    # В модель отправим только признаки, которые она видела на обучении.
    X = table[fields].copy()
    for col in fields:
        # Десятичную запятую заменяем точкой. Пустое значение разрешаем,
        # а опечатку вроде '12кг' показываем пользователю.
        values = X[col].astype("string").str.strip().replace("", pd.NA)
        numbers = pd.to_numeric(values.str.replace(",", ".", regex=False), errors="coerce")
        bad = values.notna() & (numbers.isna() | ~np.isfinite(numbers) | (numbers < 0))
        if col == "Age day":
            bad = bad | (numbers == 0).fillna(False)
        if bad.any():
            st.error(f"Проверьте {col}, строка данных № {bad[bad].index[0] + 1}. "
                     "Нужны неотрицательные числа, возраст должен быть больше нуля.")
            st.stop()
        X[col] = numbers.astype(float)

    if X.isna().all(axis=1).any():
        st.error("В одной из строк отсутствуют все восемь признаков.")
        st.stop()

    st.write(f"Образцов в файле — {len(X)}. Пропущено значений — {X.isna().sum().sum()}.")
    with st.expander("Посмотреть исходные данные"):
        st.dataframe(table.head(10), hide_index=True)

    # На каждом новом проходе Streamlit пересчитывает прогноз для текущего файла.
    # fit здесь не вызываем! Он уже был в ноутбуке.
    result = table.copy()
    result["prediction"] = model.predict(X)
    # predict_proba дает две колонки, для классов 0 и 1. Нас интересует вторая.
    result["p_class_1"] = model.predict_proba(X)[:, 1].round(4)

    st.subheader("Результаты")
    st.metric("Прогноз не ниже 35 МПа", f"{result['prediction'].sum()} из {len(X)}")
    st.caption("prediction — класс, p_class_1 — оценка вероятности класса 1 от 0 до 1.")
    # На экране ставим прогноз слева, чтобы не приходилось листать до конца.
    order = ["prediction", "p_class_1"] + [c for c in table if c not in ("prediction", "p_class_1")]
    st.dataframe(result[order], hide_index=True, width="stretch")

    # index=False убирает служебную нумерацию pandas. UTF-8 с BOM удобен для Excel.
    csv_bytes = result.to_csv(index=False, sep=";").encode("utf-8-sig")
    st.download_button("Скачать predictions.csv", csv_bytes,
                       file_name="predictions.csv", mime="text/csv", type="primary")
