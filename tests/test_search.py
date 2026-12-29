import json

import numpy as np
import pytest

from datalake_explorer import semantic
from datalake_explorer.config import Config, ConfigError, SourceConfig, load_config
from datalake_explorer.lake import Lake
from datalake_explorer.pipeline import PipelineError, build_index, collect, transform
from datalake_explorer.search import Recommender, evaluate

ROWS = [
    {"id": "voiture", "title": "Repair a car", "text": "engine"},
    {"id": "pain", "title": "Bake bread", "text": "flour"},
    {"id": "sans-titre", "title": "", "text": "guitar"},
]
THEMES = [("car", "automobile"), ("bread", "boulangerie"), ("guitar", "musique")]


@pytest.fixture
def model(monkeypatch):
    """Faux modèle : un axe par thème, quelle que soit la langue."""
    embedded = []

    class Fake:
        def embed(self, texts, batch_size):
            embedded.extend(texts)
            for text in texts:
                axes = [float(any(w in text.lower() for w in theme)) for theme in THEMES]
                yield np.array([*axes, 0.01])

    monkeypatch.setattr(semantic, "_load", lambda name: Fake())
    return embedded


def index(tmp_path, rows=ROWS, **config):
    path = tmp_path / "a.json"
    path.write_text(json.dumps(rows))
    lake = Lake(tmp_path / "lake")
    fields = {"id": "id", "title": "title", "text": "text"}
    collect(lake, [SourceConfig("s", "files", fields, {"path": str(path)})])
    transform(lake)
    build_index(lake, Config(**config))
    return lake


def test_finds_meaning_without_common_words(tmp_path, model):
    recommender = Recommender(index(tmp_path, semantic=True))
    assert [r["id"] for r in recommender.recommend("boulangerie")] == ["pain"]
    assert [r["id"] for r in recommender.recommend("musique")] == ["sans-titre"]
    assert recommender.recommend("football") == []


def test_vectors_are_reused(tmp_path, model):
    index(tmp_path, semantic=True)
    model.clear()
    index(tmp_path, [*ROWS, {"id": "4", "title": "New car", "text": ""}], semantic=True)
    assert model == ["New car"]


def test_evaluate(tmp_path, model):
    recommender = Recommender(index(tmp_path, semantic=True))
    questions = [
        {"question": "automobile", "expected": ["voiture"]},
        {"question": "bread", "expected": ["pain"]},
        {"question": "x", "expected": ["absent"]},
    ]
    results, used = evaluate(recommender, questions)
    assert used == 2
    assert results["hybride"]["hit1"] == 1
    assert results["mots"]["hit1"] == 0.5  # « automobile » n'est écrit nulle part
    with pytest.raises(PipelineError):
        evaluate(recommender, questions[2:])


def test_without_semantic(tmp_path):
    recommender = Recommender(index(tmp_path))
    assert set(recommender.scores("bread")) == {"mots"}
    assert recommender.recommend("bread")[0]["id"] == "pain"


def test_unknown_index_option(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text("[index]\nsemantik = true\n")
    with pytest.raises(ConfigError, match="semantik"):
        load_config(path)
