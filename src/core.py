"""Pure logic shared by the notebooks, kept free of Databricks so it can be tested anywhere."""
import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
PHONE = re.compile(r"(?<!\w)\+?\d[\d ()-]{7,}\d(?!\w)")


def mask_pii(text):
    """Masks emails and phone-like numbers. A regex guardrail: it will not catch names or addresses."""
    return PHONE.sub("[PHONE]", EMAIL.sub("[EMAIL]", text))


def chunk(source, text, max_words=120):
    """One chunk per markdown section, split further if long. Ids stay stable between runs."""
    rows = []
    for section in re.split(r"(?m)^(?=#)", text):
        words = section.split()
        for i in range(0, len(words), max_words):
            rows.append({"id": f"{source}-{len(rows)}", "source": source,
                         "text": " ".join(words[i:i + max_words])})
    return rows


def cites_expected(answer, source):
    return f"[{source}]" in answer
