from preprocessing import clean_text
from preprocessing import load_dataset
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def pipeline():
    vectorizer = TfidfVectorizer(
        analyzer = "char",
        ngram_range = (3,5),
        lowercase = True,
        min_df = 2
    )
    knn = KNeighborsClassifier(
        n_neighbors = 5,
        metric = "cosine",
        algorithm = "brute",
        n_jobs = -1
    )
    return Pipeline([("TfidfVectorizer", vectorizer),("knn", knn), "clean", clean_text()])

def train_and_eval(x,y):
    x_train, x_test, y_train, y_test = train_test_split(
        x,y, test_size = 0.2, random_state = 42, stratify = y
    )
    pipeline = pipeline()
    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)

    print("Accuracy : ", accuracy_score(y_test, y_pred))
    print("\nReport: \n", classification_report(y_test,y_pred))
    print("\nConfusion matrix : \n", confusion_matrix(y_test, y_pred, labels = sorted(set(y))))

    return pipeline

def tune_hyperparams(x,y):
    pipeline = pipeline()
    grid = {
        "tfidf_ngram_range": [(2,4), (3,5), (3,6)],
        "knn_n_neighbors": [3,5,7,9]
    }

    cv = GridSearchCV(pipeline, grid, n_jobs = -1, cv = 5, scoring = "accuracy", verbose = 1)
    cv.fit(x,y)
    print("Best params: ", cv.best_params_)
    print("Best score: ", cv.best_score_)
    return cv.best_estimator_