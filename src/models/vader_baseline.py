from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

def vader_predict(texts, neg_th=-0.05, pos_th=0.05):
    """
    Convert VADER compound score into 3 classes:
    compound <= neg_th -> negative (0)
    compound >= pos_th -> positive (2)
    else -> neutral (1)
    """
    analyzer = SentimentIntensityAnalyzer()
    preds = []
    for t in texts:
        score = analyzer.polarity_scores(t)["compound"]
        if score <= neg_th:
            preds.append(0)
        elif score >= pos_th:
            preds.append(2)
        else:
            preds.append(1)
    return preds
