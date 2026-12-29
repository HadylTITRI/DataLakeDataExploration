"""Recherche dans la couche gold, et mesure de sa qualité."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .lake import GOLD, META
from .pipeline import PipelineError
from .semantic import embed, read_vectors
from .text import tokens

# Réglés sur la moitié de benchmarks/dba-questions.jsonl, contrôlés sur l'autre.
WORDS_WEIGHT = 0.75
# En dessous, une question est considérée comme hors sujet.
THRESHOLDS = {"mots": 0.1, "hybride": 0.24}


class Recommender:
    """Combine les mots en commun (TF-IDF) et la proximité de sens (embeddings).

    Chaque score est la moyenne de deux comparaisons : avec le titre et avec le texte.
    """

    def __init__(self, lake):
        if not lake.exists(META):
            raise PipelineError("Aucun index : lancez d'abord « dlx run »")
        self.meta = lake.read_json(META)
        self.frame = lake.read_table(GOLD)
        self.vectorizer = TfidfVectorizer(token_pattern=r"\S+", max_features=50_000)
        self.full = self.vectorizer.fit_transform(self.frame["tokens"])
        self.titles = self.vectorizer.transform(self.frame["title_tokens"])
        self.mode = "mots"
        if self.meta.get("model"):
            self.mode = "hybride"
            vectors = read_vectors(lake)
            self.title_vectors = np.array([vectors[k] for k in self.frame["title_key"]])
            self.text_vectors = np.array([vectors[k] for k in self.frame["text_key"]])

    def scores(self, question):
        """{mode: score de chaque document}"""
        query = self.vectorizer.transform([tokens(question, self.meta["language"])])
        by_title = linear_kernel(query, self.titles).ravel()
        by_text = linear_kernel(query, self.full).ravel()
        result = {"mots": np.maximum(by_title, by_text)}
        if self.mode == "hybride":
            vector = embed([question], self.meta["model"])[0]
            meaning = (self.title_vectors @ vector + self.text_vectors @ vector) / 2
            words = (by_title + by_text) / 2
            result["sens"] = meaning
            result["hybride"] = (meaning + WORDS_WEIGHT * words) / (1 + WORDS_WEIGHT)
        return result

    def recommend(self, question, top_n=15, threshold=None):
        threshold = THRESHOLDS[self.mode] if threshold is None else threshold
        result = self.frame.assign(similarity=self.scores(question)[self.mode])
        result = result[result["similarity"] >= threshold]
        result = result.sort_values("similarity", ascending=False, kind="stable")
        columns = ["similarity", "source", "id", "title", "text", "answer", "url", "cluster"]
        return result[columns].head(top_n).to_dict("records")


def evaluate(recommender, questions):
    """Rang de la première bonne réponse, pour chaque mode de recherche.

    `questions` : [{"question": str, "expected": [id, …]}]. Renvoie les mesures par
    mode et le nombre de questions dont une réponse attendue est dans l'index.
    """
    ids = recommender.frame["id"].to_numpy()
    ranks = {}
    for item in questions:
        expected = np.isin(ids, [str(i) for i in item["expected"]])
        if not expected.any():
            continue
        for mode, scores in recommender.scores(item["question"]).items():
            # À score égal, l'attendu passe après : pas de bonne note par chance.
            rank = 1 + int((scores[~expected] >= scores[expected].max()).sum())
            ranks.setdefault(mode, []).append(rank)
    if not ranks:
        raise PipelineError("Aucune réponse attendue n'est dans l'index")
    results = {}
    for mode, values in ranks.items():
        values = np.array(values)
        results[mode] = {f"hit{k}": float((values <= k).mean()) for k in (1, 5, 10)}
        results[mode]["mrr"] = float(np.where(values <= 10, 1 / values, 0).mean())
    return results, len(values)
