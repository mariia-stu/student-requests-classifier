import pickle


test_examples = [
    "Не можу увійти в особистий кабінет",
    "У кімнаті гуртожитку не працює батарея",
    "Потрібно дізнатися дату захисту лабораторної",
    "Не завантажується документ у систему",
    "Хочу змінити місце проживання в гуртожитку",
]

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

for text in test_examples:
    prediction = model.predict([text])[0]
    print(f"{text} -> {prediction}")
