"""
Math text fixes for fonts without a math prime.

Mathtext sets an apostrophe in math mode (``$k'$``) as a superscript prime,
U+2032. Fira Sans has no glyph for it, so the prime falls back to STIX: it
looks detached, and the fallback font is embedded in vector output.

When the current math font lacks U+2032 but has the modifier letter prime,
U+02B9, which is designed to sit at full size after a letter, the patched
parser sets that glyph after the nucleus instead. Sub- and superscripts still
attach as usual. Fonts that have U+2032 render as before.

The patch relies on Matplotlib's private mathtext parser. If its internals
change, the patch is skipped and primes fall back to STIX again; the test
suite detects this.
"""

import logging
from typing import Any

from matplotlib import _mathtext

_log = logging.getLogger(__name__)

MATH_PRIME = 0x2032
MODIFIER_PRIME = 0x02B9


def _lacks_math_prime(parser: Any) -> bool:
    state = parser.get_state()
    fontset = state.fontset
    fontname = state.font if state.font in fontset.fontmap else "rm"
    font = fontset._get_font(fontname)
    return font.get_char_index(MATH_PRIME) == 0 and font.get_char_index(MODIFIER_PRIME) != 0


def patch_prime() -> None:
    """
    Set math primes as U+02B9 in fonts that lack U+2032.
    """
    parser = getattr(_mathtext, "Parser", None)
    subsuper = getattr(parser, "subsuper", None)
    if subsuper is None or getattr(subsuper, "_mvdlib_prime", False):
        return

    def patched(self: Any, s: str, loc: int, toks: Any) -> Any:
        napostrophes = len(toks.get("apostrophes", []))
        if napostrophes:
            try:
                lacks = _lacks_math_prime(self)
            except Exception:  # Matplotlib internals changed: keep its behaviour.
                _log.debug("Cannot inspect the math font; leaving primes unchanged.", exc_info=True)
                lacks = False
            if lacks:
                nucleus = toks.get("nucleus", _mathtext.Hbox(0))
                primes = [
                    node
                    for _ in range(napostrophes)
                    for node in self.symbol(s, loc, {"sym": chr(MODIFIER_PRIME)})
                ]
                toks = {
                    "nucleus": _mathtext.Hlist([nucleus, *primes]),
                    "subsuper": toks.get("subsuper", []),
                }
        return subsuper(self, s, loc, toks)

    patched._mvdlib_prime = True
    parser.subsuper = patched
