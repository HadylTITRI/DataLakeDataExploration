import xml.etree.ElementTree as ElementTree

import pytest

from datalake_explorer import sources
from datalake_explorer.config import ConfigError, SourceConfig
from datalake_explorer.sources import SourceError, extract, normalize


@pytest.fixture
def api(monkeypatch):
    """Remplace le réseau par une fonction `respond(url, params)`."""

    def install(respond):
        calls = []

        def get(session, url, params=None):
            calls.append((url, dict(params or {})))
            return respond(url, params)

        monkeypatch.setattr(sources, "get_json", get)
        monkeypatch.setattr(sources, "get_xml", lambda *a, **k: ElementTree.fromstring(get(*a, **k)))
        monkeypatch.setattr(sources.time, "sleep", lambda _: None)
        return calls

    return install


def read(type_, **options):
    return list(extract(SourceConfig("s", type_, {}, options)))


def test_wikipedia_follows_continuation(api):
    def respond(url, params):
        assert url.startswith("https://fr.wikipedia.org/")
        page = params.get("gsroffset", 0)
        data = {"query": {"pages": [{"pageid": page, "title": "T", "extract": "E", "fullurl": "u"}]}}
        return data if page else data | {"continue": {"gsroffset": 20}}

    api(respond)
    records = read("wikipedia", query="q", lang="fr")
    assert [r["pageid"] for r in records] == [0, 20]
    assert normalize(records[1], "wikipedia", {}) == {
        "id": "20", "title": "T", "text": "E", "answer": "", "url": "u",
    }


def test_wikipedia_without_result(api):
    api(lambda url, params: {"batchcomplete": True})
    assert read("wikipedia", query="q") == []


def test_wikipedia_retries_when_busy(api):
    busy = {"error": {"code": "cirrussearch-too-busy-error", "info": "occupé"}}
    answers = [busy, {"query": {"pages": [{"pageid": 1}]}}]
    api(lambda url, params: answers.pop(0))
    assert read("wikipedia", query="q") == [{"pageid": 1}]
    api(lambda url, params: busy)
    with pytest.raises(SourceError, match="occupé"):
        read("wikipedia", query="q")


def test_arxiv_versions_share_an_id():
    ids = {normalize({"id": f"http://arxiv.org/abs/2612.1v{n}"}, "arxiv", {})["id"] for n in (1, 2)}
    assert ids == {"http://arxiv.org/abs/2612.1"}


def test_arxiv_pages_and_limit(api):
    def respond(url, params):
        entries = "".join(
            f"<entry><id>http://arxiv.org/abs/{params['start'] + i}</id><title>A\n  B</title>"
            "<summary>S</summary></entry>"
            for i in range(100)
        )
        return f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'

    calls = api(respond)
    records = read("arxiv", query="q", limit=150)
    assert len(records) == 150 and len(calls) == 2
    document = normalize(records[-1], "arxiv", {})
    assert document["url"] == "http://arxiv.org/abs/149"
    assert (document["title"], document["text"]) == ("A B", "S")


def test_github_skips_pull_requests(api):
    calls = api(lambda url, params: [{"number": 1, "body": None}, {"number": 2, "pull_request": {}}])
    records = read("github", repo="a/b.c")
    assert [r["number"] for r in records] == [1] and len(calls) == 1
    assert normalize(records[0], "github", {})["text"] == ""
    with pytest.raises(ConfigError):
        read("github", repo="a/../../user")


def test_hackernews(api):
    api(lambda url, params: {"hits": [{"objectID": str(params["page"]), "url": None}], "nbPages": 2})
    records = read("hackernews", query="q")
    assert [r["objectID"] for r in records] == ["0", "1"]
    assert normalize(records[1], "hackernews", {})["url"] == "https://news.ycombinator.com/item?id=1"


def test_datagouv(api):
    api(lambda url, p: {"data": [{"id": p["page"]}], "next_page": "x" if p["page"] < 3 else None})
    assert [r["id"] for r in read("datagouv", query="q")] == [1, 2, 3]


def test_rss_and_atom(api):
    feeds = {
        "rss": """<rss xmlns:content="http://purl.org/rss/1.0/modules/content/"
            xmlns:atom="http://www.w3.org/2005/Atom"><channel><title>Site</title><item>
            <title>Un</title><link>https://x.test/1</link><guid>g1</guid><description>court</description>
            <content:encoded>&lt;p&gt;long&lt;/p&gt;</content:encoded></item></channel></rss>""",
        "atom": """<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Deux</title><id>i2</id>
            <link rel="self" href="https://x.test/self"/><link href="https://x.test/2"/>
            <summary>résumé</summary></entry></feed>""",
    }
    api(lambda url, params: feeds[url])
    first, second = (normalize(r, "rss", {}) for r in read("rss", urls=["rss", "atom"]))
    assert first == {
        "id": "g1", "title": "Un", "text": "<p>long</p>", "answer": "", "url": "https://x.test/1",
    }
    assert (second["id"], second["text"], second["url"]) == ("i2", "résumé", "https://x.test/2")


def test_server_delay_is_capped():
    from urllib3 import HTTPResponse

    retry = sources.PoliteRetry()
    assert retry.get_retry_after(HTTPResponse(headers={"Retry-After": "41"})) == 41
    assert retry.get_retry_after(HTTPResponse(headers={"Retry-After": "7200"})) == 60
    assert retry.get_retry_after(HTTPResponse()) is None
