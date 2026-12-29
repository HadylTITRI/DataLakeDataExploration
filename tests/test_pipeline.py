import json
import uuid

import pytest
import sqlalchemy

from datalake_explorer import cli, sources
from datalake_explorer.config import Config, ConfigError, SourceConfig, load_config
from datalake_explorer.lake import CLEAN, Lake
from datalake_explorer.pipeline import PipelineError, build_index, collect, transform
from datalake_explorer.search import Recommender
from datalake_explorer.sources import SourceError, extract, normalize
from datalake_explorer.text import clean

ROWS = [
    {"ref": "1", "titre": "Slow SQL index", "corps": "The database index makes queries slow"},
    {"ref": "2", "titre": "Create database index", "corps": "How to index a table in a database"},
    {"ref": "3", "titre": "Bread recipe", "corps": "Baking bread with flour and yeast"},
    {"ref": "4", "titre": "Best flour", "corps": "Which flour for baking a sourdough bread"},
]
FIELDS = {"id": "ref", "title": "titre", "text": "corps"}


@pytest.fixture(params=["local", "memory"])
def lake(request, tmp_path):
    """Le même code doit marcher sur disque et sur un stockage objet."""
    return Lake(tmp_path / "lake" if request.param == "local" else f"memory://{uuid.uuid4()}/lake")


def file_source(path, rows=ROWS, name="fichiers"):
    path.write_text(json.dumps(rows))
    return SourceConfig(name, "files", FIELDS, {"path": str(path)})


def test_end_to_end(lake, tmp_path):
    source = file_source(tmp_path / "a.json")
    assert collect(lake, [source])[0].records == 4
    assert transform(lake, [source]) == 4
    meta = build_index(lake, Config())
    assert meta["documents"] == sum(c["size"] for c in meta["clusters"]) == 4

    results = Recommender(lake).recommend("slow database indexes")
    assert results[0]["id"] == "1"
    assert {r["id"] for r in results} == {"1", "2"}
    assert Recommender(lake).recommend("zzz") == []


def test_recollecting_updates_documents(lake, tmp_path):
    source = file_source(tmp_path / "a.json")
    collect(lake, [source])
    collect(lake, [file_source(tmp_path / "a.json", [ROWS[0] | {"titre": "Nouveau"}])])
    assert transform(lake) == 4  # sans configuration : utilise celle gardée dans le lac
    frame = lake.read_table(CLEAN).set_index("id")
    assert frame.loc["1", "title"] == "Nouveau"


def test_failing_source_keeps_partial_data_and_others(lake, tmp_path, monkeypatch):
    def broken(source):
        yield ROWS[0]
        raise SourceError("coupure")

    monkeypatch.setitem(sources.CONNECTORS, "broken", broken)
    bad = SourceConfig("bad", "broken", FIELDS)
    results = collect(lake, [bad, file_source(tmp_path / "a.json")])
    assert (results[0].records, results[0].error) == (1, "coupure")
    assert (results[1].records, results[1].error) == (4, None)
    assert transform(lake) == 5


def test_migrate(tmp_path, lake):
    collect(lake, [file_source(tmp_path / "a.json")])
    target = Lake(f"memory://{uuid.uuid4()}/copie")
    assert lake.copy_to(target) == 2
    assert target.list() == lake.list()
    assert transform(target) == 4


def test_empty_lake(lake):
    with pytest.raises(PipelineError):
        transform(lake)
    with pytest.raises(PipelineError):
        Recommender(lake)


@pytest.mark.parametrize("count", [1, 2, 3])
def test_tiny_or_identical_corpus(lake, tmp_path, count):
    rows = [{"ref": str(i), "titre": "same words", "corps": ""} for i in range(count)]
    collect(lake, [file_source(tmp_path / "a.json", rows)])
    transform(lake)
    assert build_index(lake, Config())["documents"] == count


def test_file_formats(tmp_path):
    import pandas as pd

    (tmp_path / "a.csv").write_text("ref,titre\n007,Été\n")
    (tmp_path / "b.jsonl").write_text('{"ref": 1}\n\n{"ref": 2}\n')
    pd.DataFrame({"ref": [3], "tags": [["x", "y"]]}).to_parquet(tmp_path / "c.parquet")

    def read(pattern):
        return list(extract(SourceConfig("f", "files", {}, {"path": str(tmp_path / pattern)})))

    assert read("*.csv") == [{"ref": "007", "titre": "Été"}]
    assert read("*.jsonl") == [{"ref": 1}, {"ref": 2}]
    assert read("*.parquet") == [{"ref": 3, "tags": ["x", "y"]}]
    with pytest.raises(SourceError):
        read("*.xml")


def test_sql(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'base.db'}"
    with sqlalchemy.create_engine(url).begin() as connection:
        connection.execute(sqlalchemy.text("CREATE TABLE t (id INTEGER, sujet TEXT)"))
        connection.execute(sqlalchemy.text("INSERT INTO t VALUES (1, 'Bonjour')"))
    source = SourceConfig("s", "sql", {}, {"url_env": "TEST_DB", "query": "SELECT * FROM t"})
    with pytest.raises(ConfigError, match="TEST_DB"):
        list(extract(source))
    monkeypatch.setenv("TEST_DB", url)
    assert list(extract(source)) == [{"id": 1, "sujet": "Bonjour"}]


class FakeApi:
    def __init__(self, monkeypatch, respond):
        self.calls = []

        def get_json(session, url, params=None, headers=None):
            self.calls.append((url, dict(params or {}), headers))
            return respond(url, params)

        monkeypatch.setattr(sources, "get_json", get_json)


def test_stackexchange(monkeypatch):
    def respond(url, params):
        if url.endswith("/questions"):
            page = params["page"]
            return {"items": [{"question_id": page, "answer_count": page % 2}], "has_more": True}
        assert url.endswith("/questions/1/answers")
        return {"items": [{"question_id": 1, "body": f"r{params['page']}"}], "has_more": params["page"] < 2}

    monkeypatch.setenv("STACKEXCHANGE_KEY", "secret")
    api = FakeApi(monkeypatch, respond)
    source = SourceConfig("s", "stackexchange", {}, {"site": "dba", "max_pages": 2})
    records = list(extract(source))
    assert [r["question_id"] for r in records] == [1, 2]
    assert [a["body"] for a in records[0]["answers"]] == ["r1", "r2"]
    assert records[1]["answers"] == []
    assert len(api.calls) == 4
    assert all(params["key"] == "secret" for _, params, _ in api.calls)


def test_rest_page_param(monkeypatch):
    FakeApi(monkeypatch, lambda url, p: {"data": [{"n": p["page"]}] if p["page"] < 3 else []})
    options = {"url": "https://x.test/a", "records": "data", "page_param": "page"}
    assert list(extract(SourceConfig("r", "rest", {}, options))) == [{"n": 1}, {"n": 2}]


def test_rest_next_link_stays_on_host(monkeypatch):
    monkeypatch.setenv("TOKEN", "t")
    links = {"https://x.test/a": "/b", "https://x.test/b": "https://evil.test/c"}
    api = FakeApi(monkeypatch, lambda url, p: {"data": [{"u": url}], "next": links[url]})
    options = {
        "url": "https://x.test/a",
        "records": "data",
        "next": "next",
        "headers_env": {"Authorization": "TOKEN"},
    }
    with pytest.raises(SourceError, match="autre serveur"):
        list(extract(SourceConfig("r", "rest", {}, options)))
    assert [call[0] for call in api.calls] == ["https://x.test/a", "https://x.test/b"]


def test_network_error_hides_key():
    session = sources.requests.Session()
    with pytest.raises(SourceError) as error:
        sources.get_json(session, "http://127.0.0.1:1/x", params={"key": "SECRET"})
    assert "SECRET" not in str(error.value)


def test_normalize():
    question = {
        "question_id": 1,
        "title": "T",
        "body": "B",
        "answers": [
            {"body": "populaire", "score": 9, "is_accepted": False},
            {"body": "acceptée", "score": 1, "is_accepted": True},
        ],
    }
    assert normalize(question, "stackexchange", {})["answer"] == "acceptée"
    # Sans correspondance, tout le texte de l'enregistrement est indexé.
    document = normalize({"a": "un", "b": {"c": ["deux", 3]}}, "files", {})
    assert document["text"] == "un deux" and document["id"]
    assert normalize({"a": [{"b": 5}]}, "files", {"title": "a.0.b"})["title"] == "5"


def test_clean():
    assert clean("<p>l&#39;index &lt;b&gt;</p>") == "l'index <b>"
    assert clean("a < b and c > d") == "a < b and c > d"


def test_config(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text('[lake]\nurl = "a"\n[[sources]]\nname = "s"\ntype = "files"\npath = "p"\n')
    assert load_config(path).sources == [SourceConfig("s", "files", {}, {"path": "p"})]
    monkeypatch.setenv("DLX_LAKE_URL", "s3://b/lake")
    assert load_config(path).lake_url == "s3://b/lake"
    with pytest.raises(ConfigError):
        SourceConfig("../x", "files")


def test_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("DLX_LAKE_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "d.json").write_text(json.dumps(ROWS))
    (tmp_path / "config.toml").write_text(
        '[[sources]]\nname = "f"\ntype = "files"\npath = "d.json"\n'
        'fields = { id = "ref", title = "titre", text = "corps" }\n'
    )
    assert cli.main(["ask", "bread"]) == 1
    assert cli.main(["run"]) == 0
    assert cli.main(["status"]) == 0
    assert cli.main(["ask", "baking bread"]) == 0
    assert "Bread recipe" in capsys.readouterr().out
    assert cli.main(["run", "inconnue"]) == 1
