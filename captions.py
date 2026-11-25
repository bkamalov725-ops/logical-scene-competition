"""Parse visual statements into object filters and logical predicates."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class ObjectFilter:
    shape: str | None = None
    color: str | None = None
    size: str | None = None
    material: str | None = None


@dataclass(frozen=True)
class Caption:
    category: str
    subject: ObjectFilter
    reference: ObjectFilter | None = None
    number: int | None = None
    relation: str | None = None
    comparison: str | None = None
    negated: bool = False


ATTRIBUTES = {
    "shape": {
        "cube": ("cube", "cubes", "block", "blocks", "cubical"),
        "sphere": ("sphere", "spheres", "ball", "balls", "spherical"),
        "cylinder": ("cylinder", "cylinders", "cylindrical"),
    },
    "color": {
        "gray": ("gray", "grey"),
        **{color: (color,) for color in ("red", "blue", "green", "brown", "purple", "cyan", "yellow")},
    },
    "size": {
        "small": ("small", "little", "tiny"),
        "large": ("large", "big"),
    },
    "material": {
        "metal": ("metal", "metallic", "shiny"),
        "rubber": ("rubber", "matte", "rubbery"),
    },
}
OBJECT_WORDS = {"object", "objects", "thing", "things", "shape", "shapes", "item", "items"}
ATTRIBUTE_WORDS = {
    word: (field, value)
    for field, values in ATTRIBUTES.items()
    for value, words in values.items()
    for word in words
}
NUMBERS = {
    word: value
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}

_INTRO = re.compile(
    r"^(?:(?:in|within) (?:this|the) (?:image|picture|scene)\s*,?\s*|"
    r"there (?:is|are|exists?)\s+|(?:this|the) (?:image|picture|scene) (?:shows|contains|has)\s+|"
    r"you can see\s+)"
)
_TAIL = re.compile(
    r"\s+(?:can be (?:seen|found)|(?:is|are) (?:visible|present|located|positioned)|"
    r"is|are|appears?|stands?|sits?|lies|exists?|(?:in|within) (?:this|the) (?:image|picture|scene)|"
    r"in total)$"
)
_ARTICLE = re.compile(r"^(?:a|an|the|some|any)\s+")
_SPLIT_AFTER_REFERENCE = re.compile(r"\s*,\s*|\s+(?=there (?:is|are|exists?)\s)|\s+(?:is|are|sits?|stands?|lies)\s+")
_COUNT = re.compile(r"^(?:(?:exactly|precisely|only)\s+)?([a-z]+|[0-9]+)\s+(.+)$")
_NUMBER_OF = re.compile(r"^(?:the )?(?:number|count) of (.+?) (?:is|equals) ([a-z]+|[0-9]+)$")
_NEGATION = re.compile(r"^(?:no|not (?:a|an|any)|without)\s+(.+)$")
_BINDING = re.compile(r"\s+(?:and|as well as|along with|together with)\s+")

_SPATIAL_RELATIONS = {
    "left": r"(?:(?:to|on) the |to |on |the )?left(?: hand)?(?: side)? of",
    "right": r"(?:(?:to|on) the |to |on |the )?right(?: hand)?(?: side)? of",
    "front": r"(?:in front of|ahead of)",
    "behind": r"(?:behind|in back of|to the rear of)",
}
_POSITION_RELATIONS = {
    "left": r"left(?: hand)?(?: side| half| part)?",
    "right": r"right(?: hand)?(?: side| half| part)?",
    "center": r"(?:center|centre|middle)",
    "top": r"(?:top|upper(?: side| half| part)?)",
    "bottom": r"(?:bottom|lower(?: side| half| part)?)",
}
_SPATIAL = re.compile(
    r"\b(?:" + "|".join(f"(?P<{name}>{pattern})" for name, pattern in _SPATIAL_RELATIONS.items()) + r")\b"
)
_POSITION = re.compile(
    r"\b(?:(?:on|in|at|to) (?:the )?|the )?(?:"
    + "|".join(f"(?P<{name}>{pattern})" for name, pattern in _POSITION_RELATIONS.items())
    + r")\b(?: of (?:this|the) (?:image|picture|scene))?"
)
_COMPARISONS = (
    ("gt", r"more (.+?) than (.+)"),
    ("lt", r"(?:fewer|less) (.+?) than (.+)"),
    ("eq", r"as many (.+?) as (.+)"),
    ("eq", r"(?:the )?(?:same|equal) (?:number|amount|count) of (.+?) (?:as|and) (.+)"),
    ("eq", r"equal numbers of (.+?) and (.+)"),
    ("gt", r"(?:the )?number of (.+?) (?:exceeds|is (?:greater|larger|higher) than) (.+)"),
    ("lt", r"(?:the )?number of (.+?) is (?:less|smaller|lower) than (.+)"),
    ("eq", r"(?:the )?number of (.+?) (?:equals|is equal to|is the same as) (.+)"),
)
_COUNT_OF = re.compile(r"^(?:(?:the )?(?:number|count) of|that of)\s+")


def _strip_intro(text: str) -> str:
    previous = None
    while previous != text:
        previous = text
        text = _INTRO.sub("", text).strip(" ,")
    return text


def _parse_object(text: str) -> ObjectFilter | None:
    text = _strip_intro(text.strip(" ,"))
    previous = None
    while previous != text:
        previous = text
        text = _TAIL.sub("", text).strip(" ,")
    text = _ARTICLE.sub("", text)
    if not text:
        return None
    fields = {}
    for word in text.split():
        if word in OBJECT_WORDS:
            continue
        attribute = ATTRIBUTE_WORDS.get(word)
        if attribute is None:
            return None
        field, value = attribute
        if field in fields and fields[field] != value:
            return None
        fields[field] = value
    return ObjectFilter(**fields)


def _parse_count(text: str) -> tuple[ObjectFilter | None, int | None]:
    text = _strip_intro(text.strip(" ,"))
    number_first = _COUNT.fullmatch(text)
    number_last = _NUMBER_OF.fullmatch(text)
    if number_last:
        object_text, number_text = number_last.groups()
    elif number_first:
        number_text, object_text = number_first.groups()
    else:
        return None, None
    number = int(number_text) if number_text.isdecimal() else NUMBERS.get(number_text)
    return _parse_object(object_text), number


def _parse_signed_object(text: str) -> tuple[ObjectFilter | None, bool]:
    text = _strip_intro(text.strip(" ,"))
    match = _NEGATION.fullmatch(text)
    return _parse_object(match[1] if match else text), match is not None


def _parse_spatial(text: str, category: str) -> Caption | None:
    match = _SPATIAL.search(text)
    if not match:
        return None
    subject_text = text[:match.start()].strip(" ,")
    reference_text = text[match.end():].strip(" ,")
    if not subject_text:
        parts = _SPLIT_AFTER_REFERENCE.split(reference_text, maxsplit=1)
        if len(parts) != 2:
            return None
        reference_text, subject_text = parts
    number = None
    negated = False
    if category == "spatial_counting":
        subject, number = _parse_count(subject_text)
    elif category == "spatial_negation":
        subject, negated = _parse_signed_object(subject_text)
    else:
        subject = _parse_object(subject_text)
    reference = _parse_object(reference_text)
    if subject is None or reference is None or (category == "spatial_counting" and number is None):
        return None
    return Caption(category, subject, reference=reference, number=number, relation=match.lastgroup, negated=negated)


def _parse_position(text: str) -> Caption | None:
    match = _POSITION.search(text)
    if not match:
        return None
    before = text[:match.start()].strip(" ,")
    after = text[match.end():].strip(" ,")
    if before and after:
        return None
    subject_text = re.sub(r"^(?:is|are|sits?|stands?|lies|contains|has)\s+", "", after) if after else before
    subject = _parse_object(subject_text)
    return Caption("position", subject, relation=match.lastgroup) if subject is not None else None


def _parse_binary(text: str, category: str) -> Caption | None:
    if category == "binding":
        parts = _BINDING.split(text)
        if len(parts) != 2:
            return None
        left, right = parts
        comparison = None
    else:
        for comparison, pattern in _COMPARISONS:
            match = re.fullmatch(pattern, text)
            if match:
                left, right = match.groups()
                right = _COUNT_OF.sub("", right)
                break
        else:
            return None
    subject = _parse_object(left)
    reference = _parse_object(right)
    if subject is None or reference is None:
        return None
    return Caption(category, subject, reference=reference, comparison=comparison)


def parse_caption(text: str, category: str) -> Caption | None:
    """Return the statement's semantics, or None when its phrasing is unsupported."""
    text = _strip_intro(" ".join(re.findall(r"[a-z]+|[0-9]+|,", text.lower())))
    category = category.strip().lower().replace("-", "_").replace(" ", "_")
    if category in {"spatial", "spatial_negation", "spatial_counting"}:
        return _parse_spatial(text, category)
    if category == "position":
        return _parse_position(text)
    if category in {"binding", "comparison"}:
        return _parse_binary(text, category)
    if category == "counting":
        subject, number = _parse_count(text)
        return Caption(category, subject, number=number) if subject is not None and number is not None else None
    if category in {"attribute", "negation"}:
        subject, negated = _parse_signed_object(text) if category == "negation" else (_parse_object(text), False)
        return Caption(category, subject, negated=negated) if subject is not None else None
    return None
