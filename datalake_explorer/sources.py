"""Connecteurs de données.

Un connecteur est une fonction `(source: SourceConfig) -> itérable de dict`
enregistrée avec `@connector("type")`. Les dicts sont stockés tels quels dans la
couche brute ; `normalize` les convertit ensuite en documents.
"""

import hashlib
import json
import logging
import os
import re
import time
import xml.etree.ElementTree as ElementTree
from itertools import islice
from urllib.parse import urljoin, urlsplit

import fsspec
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import ConfigError

log = logging.getLogger(__name__)

CONNECTORS = {}


class SourceError(Exception):
    pass


def connector(type_):
    def register(function):
        CONNECTORS[type_] = function
        return function

    return register


def extract(source):
    if source.type not in CONNECTORS:
        raise ConfigError(
            f"Source {source.name!r} : type {source.type!r} inconnu "
            f"(disponibles : {', '.join(sorted(CONNECTORS))})"
        )
    return CONNECTORS[source.type](source)


# --- HTTP --------------------------------------------------------------------


class PoliteRetry(Retry):
    """Respecte le délai demandé par le serveur, dans la limite d'une minute."""

    def get_retry_after(self, response):
        delay = super().get_retry_after(response)
        if delay:
            delay = min(delay, 60)
            log.warning("Quota du serveur atteint, reprise dans %d s", delay)
        return delay


def http_session():
    session = requests.Session()
    # Wikipédia, entre autres, refuse les clients qui ne s'identifient pas.
    session.headers["User-Agent"] = "DataLakeExplorer/0.1"
    retry = PoliteRetry(
        total=4,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        raise_on_status=False,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.mount("http://", HTTPAdapter(max_retries=retry))
    return session


def _get(session, url, **kwargs):
    # Les exceptions de requests contiennent l'URL complète, donc les clés d'API
    # passées en paramètre : on ne les propage pas.
    where = "{0.netloc}{0.path}".format(urlsplit(url))
    try:
        response = session.get(url, timeout=60, **kwargs)
    except requests.RequestException as error:
        raise SourceError(f"{where} : échec réseau ({type(error).__name__})") from None
    if not response.ok:
        try:
            data = response.json()
        except ValueError:
            data = None
        detail = ""
        if isinstance(data, dict):
            detail = data.get("error_message") or data.get("message") or ""
        raise SourceError(f"{where} : HTTP {response.status_code} {detail}".rstrip())
    return where, response


def get_json(session, url, **kwargs):
    where, response = _get(session, url, **kwargs)
    try:
        return response.json()
    except ValueError:
        raise SourceError(f"{where} : la réponse n'est pas du JSON") from None


def get_xml(session, url, **kwargs):
    where, response = _get(session, url, **kwargs)
    try:
        return ElementTree.fromstring(response.content)
    except ElementTree.ParseError:
        raise SourceError(f"{where} : la réponse n'est pas du XML") from None


# --- Connecteurs -------------------------------------------------------------

STACKEXCHANGE_API = "https://api.stackexchange.com/2.3"


@connector("stackexchange")
def stackexchange(source):
    """Questions d'un site StackExchange, avec leurs réponses dans `answers`."""
    session = http_session()
    params = {"site": source.option("site"), "pagesize": 100, "filter": "withbody"}
    # La clé est facultative : sans elle, le quota est simplement plus bas.
    key = os.environ.get(source.options.get("key_env", "STACKEXCHANGE_KEY"))
    if key:
        params["key"] = key

    def pages(path, max_pages=None, **extra):
        page = 1
        while True:
            data = get_json(
                session, f"{STACKEXCHANGE_API}/{path}", params=params | extra | {"page": page}
            )
            yield data["items"]
            if not data.get("has_more") or page == max_pages:
                return
            if data.get("quota_remaining") == 0:
                raise SourceError("Quota StackExchange épuisé, réessayez demain")
            time.sleep(data.get("backoff", 0))
            page += 1

    for questions in pages("questions", source.options.get("max_pages"), sort="activity"):
        answers = {}
        ids = [str(q["question_id"]) for q in questions if q.get("answer_count")]
        if ids:
            for items in pages(f"questions/{';'.join(ids)}/answers", sort="votes"):
                for answer in items:
                    answers.setdefault(answer["question_id"], []).append(answer)
        for question in questions:
            yield question | {"answers": answers.get(question["question_id"], [])}


def limited(function):
    """Applique l'option `limit` (200 enregistrements par défaut)."""

    def wrapper(source):
        return islice(function(source), source.options.get("limit", 200))

    return wrapper


@connector("wikipedia")
@limited
def wikipedia(source):
    """Introductions des articles qui répondent à une recherche."""
    session = http_session()
    url = f"https://{source.options.get('lang', 'en')}.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "generator": "search",
        "gsrsearch": source.option("query"),
        "gsrlimit": 20,  # maximum accepté par l'API pour les introductions
        "prop": "extracts|info",
        "exintro": 1,
        "explaintext": 1,
        "exlimit": 20,
        "inprop": "url",
    }
    position = {}
    while True:
        # Wikipédia signale une surcharge passagère dans une réponse HTTP 200.
        for delay in (5, 10, 20, None):
            data = get_json(session, url, params=params | position)
            error = data.get("error")
            if not error:
                break
            if delay is None or not re.search("too-busy|ratelimited|maxlag", error.get("code", "")):
                raise SourceError(f"Wikipédia : {error.get('info')}")
            time.sleep(delay)
        yield from data.get("query", {}).get("pages", [])
        position = data.get("continue")
        if not position:
            return
        time.sleep(1)


@connector("arxiv")
@limited
def arxiv(source):
    """Résumés d'articles scientifiques, les plus récents d'abord."""
    session = http_session()
    start = 0
    while True:
        feed = get_xml(
            session,
            "https://export.arxiv.org/api/query",
            params={
                "search_query": source.option("query"),
                "sortBy": "submittedDate",
                "start": start,
                "max_results": 100,
            },
        )
        entries = feed_entries(feed)
        yield from entries
        if len(entries) < 100:
            return
        start += 100
        time.sleep(3)  # délai demandé par arXiv


@connector("github")
@limited
def github(source):
    """Tickets d'un dépôt, sans les pull requests."""
    session = http_session()
    # Le jeton est facultatif pour un dépôt public : sans lui, 60 requêtes par heure.
    token = os.environ.get(source.options.get("token_env", "GITHUB_TOKEN"))
    if token:
        session.headers["Authorization"] = f"Bearer {token}"
    repo = source.option("repo")
    if not re.fullmatch(r"[\w-]+/[\w.-]+", repo):
        raise ConfigError(f"Dépôt GitHub invalide : {repo!r} (attendu : proprietaire/depot)")
    page = 1
    while True:
        items = get_json(
            session,
            f"https://api.github.com/repos/{repo}/issues",
            params={"state": "all", "per_page": 100, "page": page},
        )
        yield from (item for item in items if "pull_request" not in item)
        if len(items) < 100:
            return
        page += 1


@connector("hackernews")
@limited
def hackernews(source):
    """Publications Hacker News qui répondent à une recherche."""
    session = http_session()
    page = 0
    while True:
        data = get_json(
            session,
            "https://hn.algolia.com/api/v1/search",
            params={
                "query": source.option("query"),
                "tags": "story",
                "hitsPerPage": 100,
                "page": page,
            },
        )
        yield from data["hits"]
        page += 1
        if page >= data["nbPages"]:
            return


@connector("datagouv")
@limited
def datagouv(source):
    """Fiches des jeux de données publics de data.gouv.fr."""
    session = http_session()
    page = 1
    while True:
        data = get_json(
            session,
            "https://www.data.gouv.fr/api/1/datasets/",
            params={"q": source.option("query"), "page": page, "page_size": 100},
        )
        yield from data["data"]
        if not data.get("next_page"):
            return
        page += 1


@connector("rss")
@limited
def rss(source):
    """Articles de flux RSS ou Atom."""
    session = http_session()
    for url in source.option("urls"):
        yield from feed_entries(get_xml(session, url))


def feed_entries(root):
    """Entrées d'un flux RSS ou Atom, sous une forme commune."""

    def local(element):
        return element.tag.rsplit("}", 1)[-1]

    entries = []
    for item in root.iter():
        if local(item) not in ("item", "entry"):
            continue
        entry = {}
        for child in item:
            name = local(child)
            value = " ".join("".join(child.itertext()).split())
            if name == "link":
                # Atom : <link href>, RSS : <link>texte</link>
                if child.get("rel", "alternate") == "alternate":
                    entry.setdefault("link", child.get("href") or value)
            elif value:
                entry.setdefault(name, value)
        entries.append(entry)
    return entries


@connector("rest")
def rest(source):
    """API JSON quelconque, paginée par numéro de page ou par lien suivant."""
    session = http_session()
    options = source.options
    url = source.option("url")
    host = urlsplit(url).netloc
    params = dict(options.get("params", {}))
    headers = {}
    for header, variable in options.get("headers_env", {}).items():
        if not os.environ.get(variable):
            raise ConfigError(
                f"Source {source.name!r} : variable d'environnement {variable} non définie"
            )
        headers[header] = os.environ[variable]
    page_param, next_path = options.get("page_param"), options.get("next")
    first = options.get("first_page", 1)
    max_pages = options.get("max_pages", 100)

    for page in range(first, first + max_pages):
        if page_param:
            params[page_param] = page
        data = get_json(session, url, params=params, headers=headers)
        records = get_path(data, options["records"]) if options.get("records") else data
        if isinstance(records, dict):
            records = [records]
        if records is None:
            raise SourceError(f"Aucune donnée sous {options['records']!r} dans la réponse")
        yield from records

        if next_path:
            link = get_path(data, next_path)
            if not link:
                return
            url = urljoin(url, link)
            params = {}  # déjà contenus dans le lien
            if urlsplit(url).netloc != host:
                raise SourceError("Le lien de page suivante pointe vers un autre serveur")
        elif not page_param or not records:
            return


@connector("files")
def files(source):
    """Fichiers csv, json, jsonl ou parquet, locaux ou distants."""
    path = source.option("path")
    matches = fsspec.open_files(path, "rb", compression="infer")
    if not matches:
        raise SourceError(f"Aucun fichier ne correspond à {path}")
    for match in matches:
        name = re.sub(r"\.(gz|bz2|xz|zip)$", "", match.path.lower())
        with match as file:
            if name.endswith(".csv"):
                yield from pd.read_csv(file, dtype=str, keep_default_na=False).to_dict("records")
            elif name.endswith((".jsonl", ".ndjson")):
                yield from (json.loads(line) for line in file if line.strip())
            elif name.endswith(".json"):
                data = json.load(file)
                yield from data if isinstance(data, list) else [data]
            elif name.endswith(".parquet"):
                frame = pd.read_parquet(file)
                yield from json.loads(frame.to_json(orient="records", date_format="iso"))
            else:
                raise SourceError(f"Format non pris en charge : {match.path}")


@connector("mongodb")
def mongodb(source):
    try:
        import pymongo
    except ImportError:
        raise ConfigError("Installez le connecteur : pip install '.[mongodb]'") from None
    with pymongo.MongoClient(source.secret("uri_env")) as client:
        collection = client[source.option("database")][source.option("collection")]
        yield from collection.find(source.options.get("query", {}))


@connector("sql")
def sql(source):
    try:
        import sqlalchemy
    except ImportError:
        raise ConfigError("Installez le connecteur : pip install '.[sql]'") from None
    engine = sqlalchemy.create_engine(source.secret("url_env"))
    try:
        with engine.connect() as connection:
            for row in connection.execute(sqlalchemy.text(source.option("query"))).mappings():
                yield dict(row)
    finally:
        engine.dispose()


# --- Normalisation -----------------------------------------------------------


def get_path(record, path):
    """Valeur au chemin pointé `a.b.0`, ou None."""
    for part in path.split("."):
        if isinstance(record, dict):
            record = record.get(part)
        elif isinstance(record, list) and part.isdigit() and int(part) < len(record):
            record = record[int(part)]
        else:
            return None
    return record


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _as_text(value):
    if value is None or value != value:  # NaN
        return ""
    return " ".join(_strings(value)) if isinstance(value, (dict, list)) else str(value)


# Correspondance des champs pour les types dont le format est connu.
DEFAULT_FIELDS = {
    "wikipedia": {"id": "pageid", "title": "title", "text": "extract", "url": "fullurl"},
    "arxiv": {"id": "id", "title": "title", "text": "summary", "url": "id"},
    "github": {"id": "number", "title": "title", "text": "body", "url": "html_url"},
    "hackernews": {"id": "objectID", "title": "title", "text": "story_text", "url": "url"},
    "datagouv": {"id": "id", "title": "title", "text": "description", "url": "page"},
}


def normalize(record, type_, fields):
    """Document {id, title, text, answer, url} à partir d'un enregistrement brut."""
    if type_ == "stackexchange":
        # Réponse acceptée d'abord, sinon la mieux notée.
        best = max(
            record.get("answers", []),
            key=lambda a: (a.get("is_accepted", False), a.get("score", 0)),
            default={},
        )
        return {
            "id": str(record["question_id"]),
            "title": record.get("title", ""),
            "text": record.get("body", ""),
            "answer": best.get("body", ""),
            "url": record.get("link", ""),
        }

    if type_ == "rss":
        # Les flux n'ont pas tous les mêmes balises : on prend la plus complète.
        return {
            "id": record.get("guid") or record.get("id") or record.get("link", ""),
            "title": record.get("title", ""),
            "text": next(
                (record[k] for k in ("encoded", "content", "description", "summary") if k in record),
                "",
            ),
            "answer": "",
            "url": record.get("link", ""),
        }

    fields = DEFAULT_FIELDS.get(type_, {}) | fields
    document = {
        key: _as_text(get_path(record, fields[key])) if key in fields else ""
        for key in ("id", "title", "text", "answer", "url")
    }
    if not {"title", "text", "answer"} & fields.keys():
        document["text"] = " ".join(_strings(record))
    if type_ == "hackernews" and not document["url"]:
        document["url"] = f"https://news.ycombinator.com/item?id={document['id']}"
    if type_ == "arxiv":
        # « …v2 » remplace « …v1 » au lieu de créer un doublon.
        document["id"] = re.sub(r"v\d+$", "", document["id"])
    if not document["id"]:
        content = json.dumps(record, sort_keys=True, ensure_ascii=False)
        document["id"] = hashlib.sha256(content.encode()).hexdigest()[:16]
    return document
