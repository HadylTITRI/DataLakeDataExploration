"""Lecture de config.toml."""

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(Exception):
    pass


@dataclass
class SourceConfig:
    name: str
    type: str
    fields: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)

    def __post_init__(self):
        # Le nom devient un dossier du lac.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", self.name):
            raise ConfigError(
                f"Nom de source invalide : {self.name!r} (lettres, chiffres, '.', '_' et '-')"
            )

    def option(self, key):
        if key not in self.options:
            raise ConfigError(f"Source {self.name!r} : option {key!r} manquante")
        return self.options[key]

    def secret(self, key):
        """Valeur de la variable d'environnement nommée par l'option `key`."""
        variable = self.option(key)
        if not os.environ.get(variable):
            raise ConfigError(
                f"Source {self.name!r} : variable d'environnement {variable} non définie"
            )
        return os.environ[variable]


@dataclass
class Config:
    lake_url: str = "lake"
    storage_options: dict = field(default_factory=dict)
    language: str = "english"
    min_clusters: int = 7
    max_clusters: int = 14
    semantic: bool = False
    model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    sources: list[SourceConfig] = field(default_factory=list)


def load_config(path=None) -> Config:
    path = Path(path or os.environ.get("DLX_CONFIG", "config.toml"))
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"Fichier de configuration introuvable : {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path} : {error}") from None

    sources = []
    for entry in data.get("sources", []):
        options = dict(entry)
        try:
            name, type_ = options.pop("name"), options.pop("type")
        except KeyError as error:
            raise ConfigError(f"Chaque source doit définir {error}") from None
        sources.append(SourceConfig(name, type_, options.pop("fields", {}), options))
    names = [source.name for source in sources]
    if len(names) != len(set(names)):
        raise ConfigError("Deux sources portent le même nom")

    index = data.get("index", {})
    unknown = index.keys() - {"language", "min_clusters", "max_clusters", "semantic", "model"}
    if unknown:
        raise ConfigError(f"Option inconnue dans [index] : {', '.join(sorted(unknown))}")

    lake = data.get("lake", {})
    return Config(
        lake_url=os.environ.get("DLX_LAKE_URL") or lake.get("url", "lake"),
        storage_options=lake.get("storage_options", {}),
        sources=sources,
        **index,
    )
