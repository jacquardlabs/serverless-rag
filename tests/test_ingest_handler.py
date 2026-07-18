from src.common.slug import slugify_title


def test_slugify_readable_prefix():
    key = slugify_title("Minority interest")
    assert key.startswith("pages/minority-interest-")
    assert key.endswith(".txt")


def test_slugify_strips_punctuation():
    assert slugify_title("What's Non-Controlling Interest?").startswith(
        "pages/what-s-non-controlling-interest-"
    )


def test_slugify_collapses_repeated_separators():
    assert slugify_title("A  B---C").startswith("pages/a-b-c-")


def test_slugify_is_deterministic():
    assert slugify_title("Minority interest") == slugify_title("Minority interest")


def test_single_accented_letter_titles_do_not_collide():
    # The real regression: these all slug to an empty string, so the old
    # slugify collapsed them onto pages/.txt and lost 9 of 10.
    titles = ["Ø", "Ü", "Æ", "Ñ", "ß", "Å", "Ö", "Ä", "É", "Ë"]
    keys = [slugify_title(t) for t in titles]
    assert len(set(keys)) == len(titles)
    assert "pages/.txt" not in keys


def test_distinct_titles_sharing_a_slug_do_not_collide():
    # Case/punctuation variants collapse to the same slug but must stay distinct.
    a = slugify_title("Where Is the Love")
    b = slugify_title("Where is the love")
    assert a != b
    assert a.startswith("pages/where-is-the-love-")
    assert b.startswith("pages/where-is-the-love-")
