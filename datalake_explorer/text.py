"""Nettoyage et découpage du texte."""

import html
import re
from functools import lru_cache

from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .config import ConfigError

FRENCH_STOP_WORDS = frozenset(
    """a ai ainsi alors après as au aucun aura aussi autre aux avec avoir avait avant c ce ceci cela
    ces cet cette ceux chaque chez ci comme comment d dans de des donc dont du elle elles en encore
    entre es est et étaient était étant été être eu fait faire fois font hors il ils j je l la le
    les leur leurs lors lui m ma mais me même mes moi mon n ne ni nos notre nous on ont ou où par
    parce pas peu peut plus pour pourquoi qu quand que quel quelle quelles quels qui quoi s sa sans
    se sera ses si son sont sous sur t ta te tes toi ton tous tout toute toutes très tu un une vers
    voici vos votre vous y""".split()
)
STOP_WORDS = {"english": ENGLISH_STOP_WORDS, "french": FRENCH_STOP_WORDS}


def clean(text):
    """Retire les balises HTML et décode les entités."""
    text = re.sub(r"</?[a-zA-Z][^>]*>|<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"[ \t\xa0]+", " ", html.unescape(text))
    return re.sub(r"\s*\n\s*", "\n", text).strip()


def words(text, language):
    if language not in STOP_WORDS:
        raise ConfigError(f"Langue non prise en charge : {language!r} (english ou french)")
    stop_words = STOP_WORDS[language]
    return [w for w in re.findall(r"\w+", text.lower()) if len(w) > 1 and w not in stop_words]


@lru_cache(maxsize=200_000)
def stem(word, language):
    return _stemmer(language).stem(word)


@lru_cache
def _stemmer(language):
    return SnowballStemmer(language)


def tokens(text, language):
    return " ".join(stem(word, language) for word in words(text, language))
