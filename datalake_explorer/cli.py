"""Commande `dlx`."""

import argparse
import json
import logging
import sys

from .config import ConfigError, load_config
from .lake import META, Lake
from .pipeline import PipelineError, build_index, collect, transform
from .search import Recommender, evaluate


def _select(config, names):
    known = {source.name: source for source in config.sources}
    unknown = set(names) - known.keys()
    if unknown:
        raise ConfigError(f"Source inconnue : {', '.join(sorted(unknown))}")
    selected = [known[name] for name in names] if names else config.sources
    if not selected:
        raise ConfigError("Aucune source dans la configuration")
    return selected


def _collect(lake, config, names):
    ok = True
    for result in collect(lake, _select(config, names)):
        print(f"{result.source} : {result.records} enregistrements collectés")
        if result.error:
            ok = False
            print(f"{result.source} : ERREUR {result.error}", file=sys.stderr)
    return ok


def _process(lake, config):
    print(f"{transform(lake, config.sources)} documents normalisés")
    meta = build_index(lake, config)
    print(f"{len(meta['clusters'])} thèmes :")
    for cluster in meta["clusters"]:
        print(f"  {cluster['size']:>6}  {', '.join(cluster['terms'])}")


def _status(lake, config):
    print(f"Lac : {lake.url}")
    collected = lake.raw_sources()
    for source in config.sources:
        state = "collectée" if source.name in collected else "jamais collectée"
        print(f"  {source.name} ({source.type}) : {state}")
    for name in collected.keys() - {source.name for source in config.sources}:
        print(f"  {name} ({collected[name]['type']}) : collectée, hors configuration")
    if lake.exists(META):
        meta = lake.read_json(META)
        print(f"Index : {meta['documents']} documents, construit le {meta['built_at']}")
    else:
        print("Index : absent")


def _ask(lake, question, top_n):
    results = Recommender(lake).recommend(question, top_n)
    if not results:
        print("Aucun document proche.")
    for rank, item in enumerate(results, 1):
        print(f"{rank}. [{item['similarity']:.0%}] {item['title'] or item['text'][:80]}")
        excerpt = " ".join((item["answer"] or item["text"]).split())
        print(f"   {excerpt[:300]}")
        print(f"   {item['source']} {item['url']}".rstrip())


def _evaluate(lake, path):
    try:
        with open(path, encoding="utf-8") as file:
            questions = [json.loads(line) for line in file if line.strip()]
    except (OSError, ValueError) as error:
        raise ConfigError(f"{path} illisible : {error}") from None
    results, used = evaluate(Recommender(lake), questions)
    print(f"{used} questions évaluées sur {len(questions)}")
    if used < len(questions):
        print("Les autres attendent des documents absents de l'index.")
    print(f"{'':10}{'1er':>8}{'top 5':>8}{'top 10':>8}{'MRR':>8}")
    for mode, r in results.items():
        print(f"{mode:10}{r['hit1']:>8.1%}{r['hit5']:>8.1%}{r['hit10']:>8.1%}{r['mrr']:>8.3f}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dlx", description=__doc__)
    parser.add_argument("-c", "--config", help="fichier de configuration (défaut : config.toml)")
    parser.add_argument("-v", "--verbose", action="store_true", help="détail des erreurs")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in [
        ("run", "collecte, transforme et indexe"),
        ("collect", "collecte seulement les données brutes"),
    ]:
        command = commands.add_parser(name, help=text)
        command.add_argument("sources", nargs="*", help="noms de sources (défaut : toutes)")
    commands.add_parser("process", help="transforme et indexe les données déjà collectées")
    commands.add_parser("status", help="état du lac et des sources")
    ask = commands.add_parser("ask", help="cherche les documents proches d'une question")
    ask.add_argument("question")
    ask.add_argument("-n", "--top", type=int, default=5)
    evaluation = commands.add_parser("evaluate", help="mesure la qualité des recommandations")
    evaluation.add_argument("file", help='JSONL : {"question": "…", "expected": ["id", …]}')
    migrate = commands.add_parser("migrate", help="copie le lac vers une autre URL")
    migrate.add_argument("url")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(message)s")
    logging.getLogger("datalake_explorer").setLevel(logging.DEBUG if args.verbose else logging.INFO)
    # requests/urllib3 journalisent les URL, donc les clés d'API.
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    try:
        config = load_config(args.config)
        lake = Lake(config.lake_url, config.storage_options)
        if args.command == "collect":
            return 0 if _collect(lake, config, args.sources) else 1
        if args.command == "run":
            ok = _collect(lake, config, args.sources)
            _process(lake, config)
            return 0 if ok else 1
        if args.command == "process":
            _process(lake, config)
        elif args.command == "status":
            _status(lake, config)
        elif args.command == "ask":
            _ask(lake, args.question, args.top)
        elif args.command == "evaluate":
            _evaluate(lake, args.file)
        elif args.command == "migrate":
            count = lake.copy_to(Lake(args.url))
            print(f"{count} fichiers copiés. Mettez lake.url = \"{args.url}\" dans la configuration.")
    except (ConfigError, PipelineError, ImportError) as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
