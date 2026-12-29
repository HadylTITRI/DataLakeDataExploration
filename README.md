# DataExplorationByRecommendation
The main purpose of this project is to test and implement an automated method of data lake NoSQL data exploaration using advanced techniques of Machine Learning and Deep Learning Algorithms, comparing and evaluating their performances and results (accuracy, the lose function, ...) . The efficacity of this proposed approch was validated using JSON files (Semi-Structered data). 
Many works of data lake data exploration exist , most of them used metadata model. So, this project proved the possibility of data mining in a big amount od data using recommandation systems.


# DataLake Explorer : le logiciel

Le prototype de recherche (dossier `notebooks/`) est devenu une application qui :

1. **collecte** des données depuis plusieurs sources : StackExchange, Wikipédia, arXiv, Hacker News, GitHub, data.gouv.fr, flux RSS, API REST, fichiers, MongoDB et bases SQL ;
2. les **stocke** dans un lac de données : un dossier local au départ, puis S3, Azure ou Google Cloud en changeant une seule ligne ;
3. les **explore** : regroupement par thèmes et recommandation des documents proches d'une question.

## Démarrage

Python 3.11 ou plus récent.

```bash
pip install -e '.[dashboard]'
dlx run                              # collecte, transforme et indexe
dlx ask "How do I speed up a query?" # recommandations dans le terminal
python dashboard.py                  # interface web sur http://127.0.0.1:8050
```

| Commande | Rôle |
| --- | --- |
| `dlx run [sources…]` | chaîne complète |
| `dlx collect [sources…]` | collecte seulement les données brutes |
| `dlx process` | retransforme et réindexe sans recollecter |
| `dlx status` | état du lac et des sources |
| `dlx ask "question" -n 5` | documents les plus proches |
| `dlx migrate URL` | copie le lac vers une autre URL |

## Sources disponibles

| `type` | Contenu | Option principale |
| --- | --- | --- |
| `stackexchange` | questions et réponses | `site` |
| `wikipedia` | introductions d'articles | `query`, `lang` |
| `arxiv` | résumés d'articles scientifiques | `query` |
| `hackernews` | publications | `query` |
| `github` | tickets d'un dépôt | `repo` |
| `datagouv` | fiches de jeux de données publics | `query` |
| `rss` | flux RSS ou Atom | `urls` |
| `rest` | API JSON quelconque | `url` |
| `files` | CSV, JSON, JSONL, Parquet | `path` |
| `mongodb` | collection MongoDB | `uri_env` |
| `sql` | base SQL | `url_env`, `query` |

Les sources de `wikipedia` à `rss` collectent 200 enregistrements au plus ; changez cette valeur avec `limit`. Aucune n'exige de clé, mais Wikipédia applique un quota par adresse IP : la collecte attend alors le délai demandé, ce qui peut prendre quelques minutes.

L'index est construit dans une seule langue (`index.language`) : évitez de mélanger français et anglais.

## Ajouter une source

Ajoutez un bloc `[[sources]]` dans `config.toml`, qui contient un exemple de chaque type. `fields` indique où trouver `id`, `title`, `text`, `answer` et `url` dans vos données ; les chemins imbriqués s'écrivent `auteur.nom` ou `tags.0`. Sans `fields`, tout le texte de l'enregistrement est indexé. Sans `id`, un enregistrement modifié à la source devient un nouveau document. Les chemins relatifs partent du dossier où la commande est lancée.

Pour un type de source nouveau, écrivez dans `datalake_explorer/sources.py` une fonction qui produit des dictionnaires :

```python
@connector("mon-type")
def mon_type(source):
    yield {"titre": "…", "texte": "…"}
```

## Secrets

Aucun secret dans `config.toml` : les options en `_env` donnent le nom d'une variable d'environnement, par exemple `STACKEXCHANGE_KEY` ou `MONGODB_URI`.

## Passer à un lac de données

```bash
pip install -e '.[s3]'                 # ou azure, gcs
dlx migrate s3://mon-bucket/lake       # copie l'existant
```

Puis changez `lake.url` dans `config.toml`, ou définissez `DLX_LAKE_URL`. Les identifiants cloud sont lus de façon standard (variables `AWS_*`, `AZURE_STORAGE_*`, identité de la machine…).

| Couche | Contenu |
| --- | --- |
| `raw/` | enregistrements d'origine, JSONL compressé, par source et par date, jamais modifiés |
| `clean/` | documents normalisés, dédoublonnés, en Parquet |
| `gold/` | documents regroupés par thème et métadonnées de l'index |

## Déploiement Azure App Service

- Commande de démarrage : `gunicorn --workers 1 --threads 8 dashboard:server`
- Variables d'application : `DLX_LAKE_URL` (`abfs://…`), les identifiants `AZURE_STORAGE_*` et les secrets des sources.
- Le tableau de bord n'a pas d'authentification et permet de lancer des collectes : activez celle d'App Service avant de l'exposer.

## Différences avec les notebooks

- Le réseau de neurones apprenait à reproduire les groupes de KMeans avant de chercher dans un seul groupe. L'application compare directement la question à tous les documents : même principe TF-IDF et cosinus, sans entraînement ni TensorFlow.
- Pour StackExchange, chaque question est présentée avec sa réponse acceptée, sinon la mieux notée. Toutes les réponses restent dans `raw/`.
- Les notebooks restent exécutables à la main ; définissez avant `site`, `user_question` et la variable `STACKEXCHANGE_KEY`.

## Tests

```bash
pip install -e '.[dev]' && pytest
```
