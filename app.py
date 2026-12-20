import pickle
from pathlib import Path
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Car Price Prediction", layout="wide")
st.title("Предсказание стоимости автомобиля")

with open(Path(__file__).parent / "model.pickle", "rb") as f:
    model_data = pickle.load(f)

model = model_data["model"]
features = model_data["features"]

@st.cache_data
def load_data():
    return pd.read_csv("https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv")

tab1, tab2, tab3 = st.tabs(["Анализ данных", "Предсказание стоимости", "Коэффициенты модели"])

# Анализ данных
with tab1:
    df = load_data()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.histplot(df["selling_price"], bins=50, ax=axes[0, 0])
    axes[0, 0].set_title("Распределение стоимости")

    sns.scatterplot(data=df, x="year", y="selling_price", ax=axes[0, 1])
    axes[0, 1].set_title("Зависимость стоимости от года выпуска")

    sns.boxplot(data=df, x="transmission", y="selling_price", ax=axes[1, 0])
    axes[1, 0].set_title("Стоимость по типу коробки передач")
    
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=axes[1, 1])
    axes[1, 1].set_title("Корреляции числовых признаков")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# Предсказание стоимости
with tab2:
    brands = ["Ambassador"] + [f.removeprefix("name_") for f in features if f.startswith("name_")]

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            name = st.selectbox("Марка", brands)
            year = st.number_input("Год выпуска", 1983, 2020, 2015)
            km_driven = st.number_input("Пробег, км", min_value=0, value=60000)
            mileage = st.number_input("Топливная экономичность, км/л или км/кг", min_value=0.1, value=20.0)
            engine = st.number_input("Объём двигателя, см³", min_value=1, value=1500)
            max_power = st.number_input("Мощность, bhp", min_value=1.0, value=100.0)
            torque = st.number_input("Torque, N·m", min_value=1.0, value=190.0)

        with col2:
            max_torque_rpm = st.number_input("Max torque RPM", min_value=1, value=2000)
            fuel = st.selectbox("Топливо", ["Petrol", "Diesel", "CNG", "LPG"])
            seller_type = st.selectbox("Тип продавца", ["Individual", "Dealer", "Trustmark Dealer"])
            transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])
            owner = st.selectbox("Владелец", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"])
            seats = st.selectbox("Количество мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)

        submitted = st.form_submit_button("Предсказать стоимость")

    if submitted:
        X = pd.DataFrame(0.0, index=[0], columns=features)

        numeric = {"year": year, "km_driven": km_driven, "mileage": mileage, "engine": engine, "max_power": max_power, "torque": torque, "max_torque_rpm": max_torque_rpm}

        for key, value in numeric.items():
            X.loc[0, key] = value

        categorical = {"name": name, "fuel": fuel, "seller_type": seller_type, "transmission": transmission, "owner": owner, "seats": seats}

        for key, value in categorical.items():
            column = f"{key}_{value}"
            if column in features:
                X.loc[0, column] = 1

        age = 2020 - year

        X["age_squared"] = age ** 2
        X["power_per_liter"] = 1000 * max_power / engine
        X["km_per_year"] = km_driven / (age + 1)
        X["multiple_owners"] = int(owner in ["Third Owner", "Fourth & Above Owner"])
        X["dealer_low_owners"] = int(owner in ["First Owner", "Second Owner"] and seller_type == "Trustmark Dealer")
        X["premium_brand"] = int(name in ["BMW", "Audi", "Mercedes-Benz", "Jaguar", "Land", "Volvo", "Lexus"])

        prediction = model.predict(X[features])[0]
        st.metric("Предсказанная стоимость", f"{prediction:,.0f} ₹")

        if prediction < 0:
            st.warning("Модель получила отрицательную стоимость. Проверьте характеристики автомобиля.")


# Коэффициенты модели
with tab3:
    coefficients = pd.Series(model.named_steps["ridge"].coef_, index=features)
    selected = coefficients.loc[coefficients.abs().nlargest(20).index].sort_values()

    fig, ax = plt.subplots(figsize=(10, 8))
    selected.plot.barh(ax=ax, color=["steelblue" if v > 0 else "indianred" for v in selected])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Коэффициент модели")
    ax.set_title("20 наибольших по модулю коэффициентов")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.write("Если коэффициент положительный, то при увеличении значения соответствующего признака предсказанная стоимость автомобиля растёт, а если отрицательный - снижается. Поскольку признаки были стандартизированы, величины коэффициентов можно сравнивать между собой.")