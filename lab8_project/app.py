import pickle

import streamlit as st


with open("model.pkl", "rb") as file:
    model = pickle.load(file)

st.set_page_config(page_title="Класифікація звернень", page_icon="📩")

st.title("Класифікація звернень студентів")
st.write(
    "Цей прототип визначає тип звернення студента за введеним текстом. "
    "Система може віднести звернення до однієї з трьох категорій: "
    "навчання, гуртожиток або технічна проблема."
)

user_text = st.text_area("Введіть текст звернення:", height=150)

if st.button("Визначити категорію"):
    if user_text.strip() == "":
        st.warning("Будь ласка, введіть текст звернення.")
    else:
        prediction = model.predict([user_text])[0]
        st.success(f"Категорія звернення: {prediction}")
