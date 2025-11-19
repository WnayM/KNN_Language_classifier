# predict.py
import joblib
from preprocessing import clean_text


def predict_language(text: str) -> str:
    model = joblib.load("model/knn_langid.joblib")

    text_clean = clean_text(text)
    predicted = model.predict([text_clean])[0]

    return predicted


if __name__ == "__main__":
    while True:
        s = input("Write smth: ").strip()
        if s.lower() == "exit":
            break
        print("Language:", predict_language(s))
