"""Stockage du lac : dossier local, S3, Azure ou GCS selon l'URL (via fsspec).

raw/source=<nom>/date=<jour>/<horodatage>-<n>.jsonl.gz   données brutes, jamais modifiées
raw/source=<nom>/_source.json                            type et correspondance des champs
clean/documents.parquet                                  documents normalisés
gold/documents.parquet, gold/meta.json                   documents regroupés par thème
"""

import gzip
import json
import shutil
from datetime import datetime, timezone

import fsspec
import pandas as pd

CLEAN = "clean/documents.parquet"
GOLD = "gold/documents.parquet"
META = "gold/meta.json"


class Lake:
    def __init__(self, url, storage_options=None):
        self.url = str(url)
        self.fs, self.root = fsspec.core.url_to_fs(self.url, **(storage_options or {}))
        self.root = self.root.rstrip("/")

    def _path(self, key):
        return f"{self.root}/{key}"

    def exists(self, key):
        self.fs.invalidate_cache()
        return self.fs.exists(self._path(key))

    def list(self, prefix=""):
        """Clés de tous les fichiers sous `prefix`, triées."""
        self.fs.invalidate_cache()
        base = self._path(prefix).rstrip("/")
        if not self.fs.exists(base):
            return []
        return sorted(path[len(self.root) + 1 :] for path in self.fs.find(base))

    def write(self, key, data: bytes):
        path = self._path(key)
        self.fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
        with self.fs.open(path, "wb") as file:
            file.write(data)

    def read(self, key) -> bytes:
        with self.fs.open(self._path(key), "rb") as file:
            return file.read()

    def write_json(self, key, value):
        self.write(key, json.dumps(value, ensure_ascii=False, indent=2).encode())

    def read_json(self, key):
        return json.loads(self.read(key))

    def write_table(self, key, frame: pd.DataFrame):
        path = self._path(key)
        self.fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
        with self.fs.open(path, "wb") as file:
            frame.to_parquet(file, index=False)

    def read_table(self, key) -> pd.DataFrame:
        with self.fs.open(self._path(key), "rb") as file:
            return pd.read_parquet(file)

    # --- Couche brute ---

    def raw_writer(self, source):
        return RawWriter(self, source)

    def raw_sources(self):
        """{nom: {"type", "fields"}} pour chaque source déjà collectée."""
        return {
            key.split("/")[1].removeprefix("source="): self.read_json(key)
            for key in self.list("raw")
            if key.endswith("/_source.json")
        }

    def read_raw(self, name):
        """Enregistrements bruts d'une source, du plus ancien au plus récent."""
        for key in self.list(f"raw/source={name}"):
            if key.endswith(".jsonl.gz"):
                for line in gzip.decompress(self.read(key)).splitlines():
                    yield json.loads(line)

    # --- Migration ---

    def copy_to(self, target: "Lake"):
        """Copie tout le lac vers un autre ; renvoie le nombre de fichiers."""
        keys = self.list()
        for key in keys:
            path = target._path(key)
            target.fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
            with self.fs.open(self._path(key), "rb") as src, target.fs.open(path, "wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
        return len(keys)


class RawWriter:
    """Écrit les enregistrements par lots, y compris ceux reçus avant une erreur."""

    BATCH = 1000

    def __init__(self, lake, source):
        now = datetime.now(timezone.utc)
        self.lake = lake
        self.source = source
        self.prefix = f"raw/source={source.name}/date={now:%Y-%m-%d}/{now:%Y%m%dT%H%M%S%f}"
        self.count = self.parts = 0
        self.buffer = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._flush()

    def add(self, record):
        self.buffer.append(json.dumps(record, ensure_ascii=False, default=str))
        self.count += 1
        if len(self.buffer) >= self.BATCH:
            self._flush()

    def _flush(self):
        if not self.buffer:
            return
        if self.parts == 0:
            self.lake.write_json(
                f"raw/source={self.source.name}/_source.json",
                {"type": self.source.type, "fields": self.source.fields},
            )
        data = ("\n".join(self.buffer) + "\n").encode()
        self.lake.write(f"{self.prefix}-{self.parts:05d}.jsonl.gz", gzip.compress(data))
        self.parts += 1
        self.buffer = []
