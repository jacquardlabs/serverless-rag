import hashlib
import re


def slugify_title(title: str) -> str:
    """Wikipedia page title -> collision-safe source object key.

    'Minority interest' -> 'pages/minority-interest-3b1f0a2c.txt'

    A readable slug alone is lossy on a real corpus: distinct titles can
    collapse to the same slug. The single-accented-letter pages ("Ø", "Ü",
    "Æ", …) all strip to an empty string, and case/punctuation variants of a
    title share a slug too — either way the last one written silently clobbers
    the rest. Appending a short deterministic hash of the *full* title
    guarantees a unique key per distinct title while keeping the slug readable
    for the common case. Callers must persist the returned key (the query path
    reads it back from vector metadata) rather than recomputing it.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:8]
    return f"pages/{slug}-{digest}.txt" if slug else f"pages/{digest}.txt"
