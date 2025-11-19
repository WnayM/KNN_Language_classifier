from preprocessing import clean_text, load_dataset
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.base import BaseEstimator, TransformerMixin
import joblib


class TextCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [clean_text(text) for text in X]


def build_pipeline():
    return Pipeline([
        ("clean", TextCleaner()),
        ("tfidf", TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            lowercase=True,
            min_df=2
        )),
        ("knn", KNeighborsClassifier(
            n_neighbors=5,
            metric="cosine",
            algorithm="brute",
            n_jobs=-1
        ))
    ])


def train_and_eval(X, Y):
    x_train, x_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42, stratify=Y
    )

    model = build_pipeline()
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nReport:\n", classification_report(y_test, y_pred))
    print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))

    return model


def tune_hyperparams(X, Y):
    model = build_pipeline()

    grid = {
        "tfidf__ngram_range": [(2, 4), (3, 5), (3, 6)],
        "knn__n_neighbors": [3, 5, 7, 9],
    }

    cv = GridSearchCV(model, grid, cv=5, n_jobs=-1, scoring="accuracy", verbose=1)
    cv.fit(X, Y)

    print("Best params:", cv.best_params_)
    print("Best score:", cv.best_score_)

    return cv.best_estimator_


if __name__ == "__main__":
    X, Y = load_dataset("data")
    model = train_and_eval(X, Y)
    joblib.dump(model, "model/knn_langid.joblib")
