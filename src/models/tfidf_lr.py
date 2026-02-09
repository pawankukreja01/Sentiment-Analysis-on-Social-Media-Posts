from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

def train_tfidf_lr(train_texts, train_labels, *, ngram_range=(1,2), max_features=50000, C=2.0):
    """
    Returns a sklearn Pipeline: TF-IDF -> Logistic Regression
    """
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=ngram_range,
            max_features=max_features
        )),
        ("clf", LogisticRegression(
            C=C,
            max_iter=2000,
            n_jobs=None  # works across OS; can set to -1 sometimes
        ))
    ])
    model.fit(train_texts, train_labels)
    return model
