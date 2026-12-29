"""Vecteurs de sens (embeddings) des documents et des questions."""

import hashlib
import io
import logging
from functools import lru_cache

import numpy as np

from .config import ConfigError

log = logging.getLogger(__name__)

VECTORS = "gold/embeddings.npz"
# Le modèle ne lit que les 128 premiers mots environ : inutile d'envoyer plus.
MAX_CHARS = 600


@lru_cache(maxsize=1)
def _load(model):
    try:
        from fastembed import TextEmbedding
    except ImportError:
        raise ConfigError(
            "Recherche par le sens : pip install '.[semantic]', "
            "ou mettez semantic = false dans la configuration"
        ) from None
    return TextEmbedding(model)


def embed(texts, model):
    """Matrice de vecteurs de norme 1, un par texte."""
    vectors = np.array(list(_load(model).embed(texts, batch_size=64)), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-9)


def embed_documents(lake, frame, model):
    """Calcule les vecteurs des titres et des textes, sans refaire ceux déjà connus.

    Ajoute au tableau les colonnes `title_key` et `text_key`, clés de ces vecteurs.
    """
    text = frame["text"].where((frame["title"] != "") | (frame["text"] != ""), frame["answer"])
    full = [". ".join(filter(None, pair))[:MAX_CHARS] for pair in zip(frame["title"], text)]
    titles = [title[:MAX_CHARS] or whole for title, whole in zip(frame["title"], full)]

    def key(value):
        return hashlib.sha256(f"{model}\0{value}".encode()).hexdigest()[:32]

    frame["title_key"] = [key(value) for value in titles]
    frame["text_key"] = [key(value) for value in full]
    texts = {key(value): value for value in titles + full}

    known = read_vectors(lake) if lake.exists(VECTORS) else {}
    vectors = {k: known[k] for k in texts if k in known}
    # Triés par longueur : les lots sont homogènes, donc plus rapides.
    missing = sorted(texts.keys() - vectors.keys(), key=lambda k: len(texts[k]))
    if missing:
        log.info("Calcul du sens de %d textes (%d déjà connus)…", len(missing), len(vectors))
        vectors.update(zip(missing, embed([texts[k] for k in missing], model)))

    buffer = io.BytesIO()
    np.savez(buffer, keys=np.array(list(vectors)), vectors=np.array(list(vectors.values())))
    lake.write(VECTORS, buffer.getvalue())


def read_vectors(lake):
    with np.load(io.BytesIO(lake.read(VECTORS))) as data:
        return dict(zip(data["keys"].tolist(), data["vectors"]))
