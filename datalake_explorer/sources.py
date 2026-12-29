"""Connecteurs de données.

Un connecteur est une fonction `(source: SourceConfig) -> itérable de dict`
enregistrée avec `@connector("type")`. Les dicts sont stockés tels quels dans la
couche brute ; `normalize` les convertit ensuite en documents.
"""

import hashlib
import json
import os
import re
import time
from urllib.parse import urljoin, urlsplit

import fsspec
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import ConfigError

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


def http_session():
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        raise_on_status=False,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.mount("http://", HTTPAdapter(max_retries=retry))
    return session


def get_json(session, url, **kwargs):
    # Les exceptions de requests contiennent l'URL complète, donc les clés d'API
    # passées en paramètre : on ne les propage pas.
    where = "{0.netloc}{0.path}".format(urlsplit(url))
    try:
        response = session.get(url, timeout=60, **kwargs)
    except requests.RequestException as error:
        raise SourceError(f"{where} : échec réseau ({type(error).__name__})") from None
    try:
        data = response.json()
    except ValueError:
        data = None
    if not response.ok:
        detail = data.get("error_message", "") if isinstance(data, dict) else ""
        raise SourceError(f"{where} : HTTP {response.status_code} {detail}".rstrip())
    if data is None:
        raise SourceError(f"{where} : la réponse n'est pas du JSON")
    return data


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

    document = {
        key: _as_text(get_path(record, fields[key])) if key in fields else ""
        for key in ("id", "title", "text", "answer", "url")
    }
    if not {"title", "text", "answer"} & fields.keys():
        document["text"] = " ".join(_strings(record))
    if not document["id"]:
        content = json.dumps(record, sort_keys=True, ensure_ascii=False)
        document["id"] = hashlib.sha256(content.encode()).hexdigest()[:16]
    return document
