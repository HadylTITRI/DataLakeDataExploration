"""Étapes du traitement : collecte (raw) → transformation (clean) → indexation (gold)."""

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import linear_kernel

from .lake import CLEAN, GOLD, META
from .sources import extract, normalize
from .text import clean, stem, tokens, words

log = logging.getLogger(__name__)


class PipelineError(Exception):
    pass


@dataclass
class CollectResult:
    source: str
    records: int
    error: str | None = None


def collect(lake, sources):
    """Collecte chaque source ; l'échec de l'une n'empêche pas les autres."""
    results = []
    for source in sources:
        writer = lake.raw_writer(source)
        error = None
        try:
            with writer:
                for record in extract(source):
                    writer.add(record)
        except Exception as exception:
            log.debug("Échec de %s", source.name, exc_info=True)
            error = str(exception) or type(exception).__name__
        results.append(CollectResult(source.name, writer.count, error))
    return results


def transform(lake, sources=()):
    """Normalise toutes les données brutes, en gardant la dernière version de chaque document."""
    configured = {s.name: {"type": s.type, "fields": s.fields} for s in sources}
    documents = {}
    for name, stored in lake.raw_sources().items():
        # La configuration actuelle prime : on peut corriger `fields` sans recollecter.
        spec = configured.get(name, stored)
        for record in lake.read_raw(name):
            document = normalize(record, spec["type"], spec["fields"])
            for key in ("title", "text", "answer"):
                document[key] = clean(document[key])
            if document["title"] or document["text"] or document["answer"]:
                documents[name, document["id"]] = {"source": name, **document}
    if not documents:
        raise PipelineError("Aucune donnée dans le lac : lancez d'abord la collecte")
    lake.write_table(CLEAN, pd.DataFrame(documents.values()))
    return len(documents)


def build_index(lake, config):
    """Regroupe les documents par thème et écrit la couche gold."""
    if not lake.exists(CLEAN):
        raise PipelineError("Aucun document : lancez d'abord la transformation")
    frame = lake.read_table(CLEAN)
    language = config.language
    frame["title_tokens"] = [tokens(title, language) for title in frame["title"]]
    # Sans titre ni texte, la réponse est le seul contenu à indexer.
    body = (frame["title"] + " " + frame["text"]).where(
        (frame["title"] != "") | (frame["text"] != ""), frame["answer"]
    )
    frame["tokens"] = [tokens(text, language) for text in body]
    if not frame["tokens"].str.strip().any():
        raise PipelineError("Les documents ne contiennent aucun mot exploitable")

    vectorizer = TfidfVectorizer(token_pattern=r"\S+", max_features=50_000)
    matrix = vectorizer.fit_transform(frame["tokens"])
    labels, silhouette = _cluster(matrix, config.min_clusters, config.max_clusters)
    frame["cluster"] = labels

    # Les racines (« databas ») sont remplacées par leur mot le plus fréquent.
    surface = defaultdict(Counter)
    for text in body:
        for word in words(text, language):
            surface[stem(word, language)][word] += 1
    vocabulary = vectorizer.get_feature_names_out()
    clusters = []
    for label, size in frame["cluster"].value_counts().items():
        weights = matrix[(frame["cluster"] == label).to_numpy()].sum(axis=0).A1
        top = [vocabulary[i] for i in weights.argsort()[::-1][:6] if weights[i] > 0]
        clusters.append(
            {
                "id": int(label),
                "size": int(size),
                "terms": [surface[term].most_common(1)[0][0] for term in top],
            }
        )

    lake.write_table(GOLD, frame)
    meta = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "language": language,
        "documents": len(frame),
        "sources": {k: int(v) for k, v in frame["source"].value_counts().items()},
        "silhouette": silhouette,
        "clusters": clusters,
    }
    lake.write_json(META, meta)  # en dernier : signale un index complet
    return meta


def _cluster(matrix, low, high):
    """KMeans avec le nombre de groupes qui maximise la silhouette."""
    count = matrix.shape[0]
    best = ([0] * count, None)
    for k in range(max(2, min(low, count - 1)), min(high, count - 1) + 1):
        labels = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=3).fit_predict(matrix)
        sample = min(count, 5000)
        try:
            score = float(silhouette_score(matrix, labels, sample_size=sample, random_state=42))
        except ValueError:  # un seul groupe non vide (documents identiques)
            continue
        if best[1] is None or score > best[1]:
            best = (labels, score)
    return best


class Recommender:
    """Recherche par similarité cosinus dans la couche gold."""

    def __init__(self, lake):
        if not lake.exists(META):
            raise PipelineError("Aucun index : lancez d'abord « dlx run »")
        self.meta = lake.read_json(META)
        self.frame = lake.read_table(GOLD)
        self.vectorizer = TfidfVectorizer(token_pattern=r"\S+", max_features=50_000)
        self.full = self.vectorizer.fit_transform(self.frame["tokens"])
        self.titles = self.vectorizer.transform(self.frame["title_tokens"])

    def recommend(self, question, top_n=15, threshold=0.1):
        query = self.vectorizer.transform([tokens(question, self.meta["language"])])
        # Le titre seul repère les questions proches, le texte complet le reste.
        scores = linear_kernel(query, self.titles).ravel()
        scores = scores.clip(min=linear_kernel(query, self.full).ravel())
        result = self.frame.assign(similarity=scores)
        result = result[result["similarity"] >= threshold]
        result = result.sort_values("similarity", ascending=False, kind="stable")
        columns = ["similarity", "source", "id", "title", "text", "answer", "url", "cluster"]
        return result[columns].head(top_n).to_dict("records")
