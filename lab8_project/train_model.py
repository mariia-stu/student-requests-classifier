import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def main():
    data = pd.read_csv("student_requests.csv")

    x = data["text"]
    y = data["category"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", MultinomialNB()),
    ])

    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)

    print("Точність моделі:", round(accuracy * 100, 2), "%")
    print()
    print(classification_report(y_test, predictions))

    with open("model.pkl", "wb") as file:
        pickle.dump(model, file)

    print("Модель збережено у файл model.pkl")


if __name__ == "__main__":
    main()
