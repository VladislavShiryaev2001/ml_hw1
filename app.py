import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Car Price Prediction", layout="wide")

st.title("🚗 Предсказание стоимости автомобиля")
st.markdown("Это интерактивное приложение анализирует данные и предсказывает цену авто на основе обученной модели.")

@st.cache_data
def load_data():
    url_train = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'
    df_train = pd.read_csv(url_train)
    return df_train

df_train = load_data()

st.header("1. Анализ данных (EDA)")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Распределение цен")
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    sns.histplot(df_train['selling_price'], bins=50, kde=True, ax=ax1)
    ax1.set_title("Гистограмма цен")
    st.pyplot(fig1)

with col2:
    st.subheader("Цена от года выпуска")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.scatterplot(data=df_train, x='year', y='selling_price', alpha=0.5, ax=ax2)
    ax2.set_title("Зависимость цены от года")
    st.pyplot(fig2)

st.header("2. Предсказание цены")

try:
    with open('model_pipeline.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    model = artifacts['model']
    columns = artifacts['columns']
    
    col_input1, col_input2, col_input3 = st.columns(3)
    
    with col_input1:
        year = st.number_input("Год выпуска", min_value=1980, max_value=2024, value=2015)
        km_driven = st.number_input("Пробег (км)", min_value=0, max_value=1000000, value=50000, step=1000)
    with col_input2:
        mileage = st.number_input("Расход (kmpl)", min_value=0.0, max_value=50.0, value=18.0)
        engine = st.number_input("Объем двигателя (CC)", min_value=500, max_value=5000, value=1200)
    with col_input3:
        max_power = st.number_input("Мощность (bhp)", min_value=20.0, max_value=500.0, value=80.0)
        seats = st.selectbox("Количество мест", [2, 4, 5, 7, 8, 9])

    if st.button("Рассчитать цену"):
        input_data = pd.DataFrame({
            'year': [year], 'km_driven': [km_driven], 'mileage': [mileage],
            'engine': [engine], 'max_power': [max_power], 'seats': [seats]
        })
        
        for col in columns:
            if col not in input_data.columns:
                input_data[col] = 0
        input_data = input_data[columns]
        
        prediction = model.predict(input_data)[0]
        st.success(f"### Предсказанная стоимость: {prediction:,.0f} руб.")

except Exception as e:
    st.error(f"Ошибка загрузки модели: {e}. Убедитесь, что файл model_pipeline.pkl лежит рядом с app.py")

st.header("3. Важность признаков")
st.markdown("Веса (коэффициенты) линейной модели. Чем больше модуль веса, тем сильнее признак влияет на цену.")

try:
    if 'model' in locals():
        coefs = pd.DataFrame({
            'feature': columns,
            'coef': model.coef_
        })
        coefs['abs_coef'] = coefs['coef'].abs()
        coefs = coefs.sort_values(by='abs_coef', ascending=False).head(10)
        
        fig3, ax3 = plt.subplots(figsize=(10, 5))
        sns.barplot(data=coefs, x='coef', y='feature', ax=ax3)
        ax3.set_title("Топ-10 самых важных признаков")
        st.pyplot(fig3)
except Exception as e:
    st.write(f"Не удалось построить график весов: {e}")