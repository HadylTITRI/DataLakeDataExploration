"""Tableau de bord : collecte des sources, recommandations et exploration des thèmes.

Local : python dashboard.py
Production : gunicorn --workers 1 --threads 8 dashboard:server
(un seul processus : l'état de la collecte en cours est gardé en mémoire)
"""

import logging
import re
import threading
import unicodedata

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, State, dash_table, dcc, html

from datalake_explorer.config import ConfigError, SourceConfig, load_config
from datalake_explorer.lake import META, Lake
from datalake_explorer.pipeline import PipelineError, build_index, collect, transform
from datalake_explorer.search import Recommender

log = logging.getLogger(__name__)
config = load_config()
lake = Lake(config.lake_url, config.storage_options)

app = dash.Dash(
    __name__,
    title="DataLake Explorer",
    suppress_callback_exceptions=True,
    external_stylesheets=[dbc.themes.SANDSTONE],
)
server = app.server


# Sources qu'on peut ajouter depuis l'interface : (libellé, option, exemple).
# Uniquement des serveurs connus : une URL libre laisserait un visiteur
# faire interroger le réseau interne par le serveur.
QUICK_SOURCES = {
    "wikipedia": ("Wikipédia", "query", "ex. data lake"),
    "arxiv": ("arXiv", "query", "ex. cat:cs.DB"),
    "hackernews": ("Hacker News", "query", "ex. data lake"),
    "github": ("Tickets GitHub", "repo", "ex. proprietaire/depot"),
    "datagouv": ("data.gouv.fr", "query", "ex. transport"),
    "stackexchange": ("StackExchange", "site", "ex. datascience"),
}


def quick_source(type_, value):
    _, option, _ = QUICK_SOURCES[type_]
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_value.lower()).strip("-")
    if not slug:
        raise ConfigError(f"Valeur invalide : {value}")
    options = {option: value}
    if type_ == "stackexchange":
        options["max_pages"] = 5
    if type_ == "wikipedia":
        options["lang"] = "fr" if config.language == "french" else "en"
    return SourceConfig(f"{type_}-{slug}", type_, options=options)


# --- Collecte en arrière-plan ------------------------------------------------


class Job:
    """Une seule collecte à la fois, suivie par l'interface."""

    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.messages = []  # (texte, couleur)

    def start(self, sources):
        with self.lock:
            if self.running:
                return
            self.running = True
            self.messages = []
        threading.Thread(target=self._run, args=(sources,), daemon=True).start()

    def _run(self, sources):
        try:
            for source in sources:
                self.messages.append((f"Collecte de {source.name}…", "info"))
                result = collect(lake, [source])[0]
                self.messages[-1] = (f"{source.name} : {result.records} enregistrements", "success")
                if result.error:
                    self.messages.append((f"{source.name} : {result.error}", "danger"))
            self.messages.append(("Transformation et indexation…", "info"))
            transform(lake, config.sources)
            meta = build_index(lake, config)
            self.messages[-1] = (
                f"Index à jour : {meta['documents']} documents, {len(meta['clusters'])} thèmes",
                "success",
            )
        except (ConfigError, PipelineError) as error:
            self.messages.append((str(error), "danger"))
        except Exception:
            log.exception("Échec du traitement")
            self.messages.append(("Erreur interne, voir les journaux du serveur", "danger"))
        finally:
            self.running = False


job = Job()
_recommender = None
_recommender_lock = threading.Lock()


def recommender():
    """Index en mémoire, rechargé quand le lac en contient un plus récent."""
    global _recommender
    with _recommender_lock:
        if (
            _recommender is None
            or lake.read_json(META)["built_at"] != _recommender.meta["built_at"]
        ):
            _recommender = Recommender(lake)
        return _recommender


# --- Pages -------------------------------------------------------------------


def card(title, *children):
    return dbc.Card(dbc.CardBody([html.H2(title, className="h5 mb-3"), *children]), className="mb-4")


def home_page():
    names = [source.name for source in config.sources]
    return dbc.Row(
        [
            dbc.Col(
                card(
                    "Collecter des données",
                    dbc.Label("Sources configurées"),
                    dbc.Checklist(
                        id="sources",
                        options=[
                            {"label": f"{s.name} ({s.type})", "value": s.name}
                            for s in config.sources
                        ],
                        value=names,
                        className="mb-3",
                    ),
                    dbc.Label("Ajouter une source (facultatif)", html_for="quick-value"),
                    dbc.InputGroup(
                        [
                            dbc.Select(
                                id="quick-type",
                                options=[
                                    {"label": label, "value": type_}
                                    for type_, (label, _, _) in QUICK_SOURCES.items()
                                ],
                                value="wikipedia",
                            ),
                            dbc.Input(id="quick-value"),
                        ],
                        className="mb-3",
                    ),
                    dbc.Button("Lancer la collecte", id="collect", className="w-100 mb-3"),
                    html.Div(id="job-messages"),
                ),
                lg=5,
            ),
            dbc.Col(
                card(
                    "Poser une question",
                    dbc.Textarea(
                        id="question", rows=4, className="mb-3", placeholder="Votre question…"
                    ),
                    dbc.Button(
                        "Chercher", id="ask", color="success", className="w-100 mb-3"
                    ),
                    dcc.Loading(html.Div(id="answers")),
                ),
                lg=7,
            ),
        ]
    )


def data_page():
    try:
        index = recommender()
    except (PipelineError, FileNotFoundError):
        return dbc.Alert("Aucun index : lancez d'abord une collecte.", color="warning")
    meta = index.meta
    names = {c["id"]: ", ".join(c["terms"][:3]) for c in meta["clusters"]}
    rows = index.frame[["source", "title", "text", "cluster"]].head(500).copy()
    rows["text"] = rows["text"].str.slice(0, 200)
    rows["cluster"] = rows["cluster"].map(names)

    def table(header, lines):
        return dbc.Table(
            [
                html.Thead(html.Tr([html.Th(h) for h in header])),
                html.Tbody([html.Tr([html.Td(v) for v in line]) for line in lines]),
            ],
            size="sm",
        )

    return html.Div(
        [
            dbc.Row(
                [
                    dbc.Col(card("Sources", table(["Source", "Documents"], meta["sources"].items())), lg=4),
                    dbc.Col(
                        card(
                            "Thèmes",
                            table(
                                ["Mots principaux", "Documents"],
                                [(", ".join(c["terms"]), c["size"]) for c in meta["clusters"]],
                            ),
                        ),
                        lg=8,
                    ),
                ]
            ),
            card(
                f"Documents ({len(rows)} affichés sur {meta['documents']})",
                dash_table.DataTable(
                    rows.to_dict("records"),
                    [
                        {"name": label, "id": key}
                        for key, label in [
                            ("source", "Source"),
                            ("title", "Titre"),
                            ("text", "Extrait"),
                            ("cluster", "Thème"),
                        ]
                    ],
                    page_size=20,
                    sort_action="native",
                    filter_action="native",
                    style_table={"overflowX": "auto"},
                    style_cell={
                        "textAlign": "left",
                        "whiteSpace": "normal",
                        "fontFamily": "inherit",
                        "padding": "6px",
                    },
                ),
            ),
        ]
    )


app.layout = html.Div(
    [
        dcc.Location(id="url"),
        dcc.Interval(id="tick", interval=1500),
        dbc.NavbarSimple(
            [
                dbc.NavItem(dbc.NavLink("Accueil", href="/", active="exact")),
                dbc.NavItem(dbc.NavLink("Données", href="/data", active="exact")),
            ],
            brand="DataLake Explorer",
            brand_href="/",
            color="primary",
            dark=True,
            className="mb-4",
        ),
        dbc.Container(id="page", fluid=True),
    ]
)


@app.callback(Output("page", "children"), Input("url", "pathname"))
def show_page(pathname):
    return data_page() if pathname == "/data" else home_page()


@app.callback(Output("quick-value", "placeholder"), Input("quick-type", "value"))
def show_example(type_):
    return QUICK_SOURCES[type_][2]


@app.callback(
    Output("job-messages", "children"),
    Output("collect", "disabled"),
    Input("tick", "n_intervals"),
    Input("collect", "n_clicks"),
    State("sources", "value"),
    State("quick-type", "value"),
    State("quick-value", "value"),
)
def run_job(_, clicks, selected, quick_type, quick_value):
    if dash.ctx.triggered_id == "collect" and clicks:
        sources = [source for source in config.sources if source.name in (selected or [])]
        if (quick_value or "").strip():
            try:
                extra = quick_source(quick_type, quick_value.strip())
                if extra.name not in [source.name for source in config.sources]:
                    sources.append(extra)
            except ConfigError as error:
                job.messages = [(str(error), "danger")]
                sources = []
        if sources:
            job.start(sources)
    messages = [
        dbc.Alert(text, color=color, className="py-2 mb-2") for text, color in list(job.messages)
    ]
    return messages, job.running


@app.callback(
    Output("answers", "children"),
    Input("ask", "n_clicks"),
    State("question", "value"),
    prevent_initial_call=True,
)
def answer(_, question):
    if not (question or "").strip():
        return dbc.Alert("Saisissez une question.", color="warning")
    try:
        results = recommender().recommend(question)
    except (PipelineError, FileNotFoundError):
        return dbc.Alert("Aucun index : lancez d'abord une collecte.", color="warning")
    if not results:
        return dbc.Alert("Aucun document proche.", color="secondary")
    items = []
    for item in results:
        title = item["title"] or item["text"][:80]
        # Les URL viennent des sources : seuls les liens web sont cliquables.
        if item["url"].startswith(("https://", "http://")):
            title = html.A(title, href=item["url"], target="_blank", rel="noopener noreferrer")
        body = item["answer"] or item["text"]
        items.append(
            dbc.ListGroupItem(
                [
                    html.Div(title, className="fw-bold"),
                    html.Small(
                        f"{item['similarity']:.0%} de similarité · {item['source']}",
                        className="text-muted",
                    ),
                    html.P(
                        body[:600] + ("…" if len(body) > 600 else ""),
                        className="mb-0 mt-1",
                        style={"whiteSpace": "pre-line"},
                    ),
                ]
            )
        )
    return dbc.ListGroup(items)


if __name__ == "__main__":
    app.run()
