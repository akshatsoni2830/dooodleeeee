"""Spacing repair for recognized text."""
import re


def close_punctuation(text: str) -> str:
    """Undo the spaces the recognizer learned to put around punctuation: 'Yes , " he said .' Only spaces are removed."""
    text = re.sub(r"\s+([.,;:!?])(?=\s|$)", r"\1", text)
    if text.count('"') % 2 == 0:
        return re.sub(r'"\s*([^"]*?)\s*"', r'"\1"', text)
    if text.startswith('" '):  # a quotation that ends on a later line
        return '"' + text[1:].lstrip()
    return re.sub(r'\s+"$', '"', text)
