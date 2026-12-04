"""Language codes and question validation shared by the service packages."""

LANGUAGES = ("zh-Hans", "zh-Hant", "th", "en", "vi")
QUESTION_LIMIT = 800


def require_question(value):
    if not isinstance(value, str):
        raise ValueError("question must be a string")
    value = value.strip()
    if not 1 <= len(value) <= QUESTION_LIMIT or "\x00" in value:
        raise ValueError(f"question must contain 1 to {QUESTION_LIMIT} characters")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise ValueError("question must be valid Unicode") from None
    return value
