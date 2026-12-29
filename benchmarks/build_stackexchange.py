"""Construit un jeu d'évaluation à partir des doublons signalés sur StackExchange.

    python benchmarks/build_stackexchange.py dba

Question posée : le titre d'une question fermée comme doublon.
Réponse attendue : la question d'origine désignée par la communauté.
Écrit `<site>-questions.jsonl` et `<site>-corpus.jsonl` (originaux et distracteurs).
Les textes sont publiés par leurs auteurs sous licence CC BY-SA.
"""

import html
import json
import os
import sys
import time
from pathlib import Path

from datalake_explorer.sources import STACKEXCHANGE_API, get_json, http_session

INCLUDE = "question.closed_details;closed_details.original_questions;original_question.question_id"
DUPLICATE_PAGES = 15
DISTRACTOR_PAGES = 20  # par ordre de tri ; sans clé, l'API s'arrête à 25


def main(site):
    session = http_session()

    def call(path, **params):
        if os.environ.get("STACKEXCHANGE_KEY"):
            params["key"] = os.environ["STACKEXCHANGE_KEY"]
        data = get_json(session, f"{STACKEXCHANGE_API}/{path}", params=params)
        time.sleep(data.get("backoff", 0.1))
        return data

    duplicate_filter = call("filters/create", include=INCLUDE, base="default")["items"][0]["filter"]
    duplicates = {}
    for page in range(1, DUPLICATE_PAGES + 1):
        data = call(
            "search/advanced", site=site, closed="true", sort="votes", pagesize=100, page=page,
            filter=duplicate_filter,
        )
        for question in data["items"]:
            originals = question.get("closed_details", {}).get("original_questions")
            if originals:
                duplicates[question["question_id"]] = {
                    "question": html.unescape(question["title"]),
                    "expected": [str(o["question_id"]) for o in originals],
                    "url": question["link"],
                }
        if not data["has_more"]:
            break

    corpus = {}

    def add(items):
        for q in items:
            corpus[q["question_id"]] = {k: q[k] for k in ("question_id", "title", "body", "link")}

    wanted = sorted({i for d in duplicates.values() for i in d["expected"]})
    for start in range(0, len(wanted), 100):
        ids = ";".join(wanted[start : start + 100])
        add(call(f"questions/{ids}", site=site, pagesize=100, filter="withbody")["items"])
    for sort in ("votes", "activity"):
        for page in range(1, DISTRACTOR_PAGES + 1):
            add(call("questions", site=site, sort=sort, pagesize=100, page=page, filter="withbody")["items"])

    # Une question posée ne doit pas se retrouver elle-même.
    corpus = {i: q for i, q in corpus.items() if i not in duplicates}
    questions = []
    for duplicate in duplicates.values():
        duplicate["expected"] = [i for i in duplicate["expected"] if int(i) in corpus]
        if duplicate["expected"]:
            questions.append(duplicate)

    folder = Path(__file__).parent
    for name, rows in (("questions", questions), ("corpus", corpus.values())):
        with open(folder / f"{site}-{name}.jsonl", "w", encoding="utf-8") as file:
            file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(f"{len(questions)} questions, {len(corpus)} documents")


if __name__ == "__main__":
    main(sys.argv[1])
