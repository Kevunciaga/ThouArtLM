"""Build wordlists/archaic_eth_est.txt: every -eth / -est word in the King James Bible and Shakespeare.

    python -I src/make_wordlist.py data/corpus_kjv/pg10.txt data/corpus_shakespeare/pg100.txt

Texts: Project Gutenberg #10 (KJV) and #100 (Complete Works of Shakespeare), both public domain.
Only the book text between the Gutenberg START and END lines is read. Output: one line per word,
"word<TAB>count", most frequent first. src/rule_check.py uses it to tell real archaic forms
("hath", "maketh", "willeth") from made-up ones ("beeth", "ameth").
"""

import re
import sys
from collections import Counter

WORD = re.compile(r"[a-z]+")
OUT = "wordlists/archaic_eth_est.txt"


def book_text(path):
    text = open(path, encoding="utf-8").read()
    start = text.index("*** START OF THE PROJECT GUTENBERG")
    end = text.index("*** END OF THE PROJECT GUTENBERG")
    return text[text.index("\n", start):end]


def main():
    counts = Counter()
    for path in sys.argv[1:]:
        words = WORD.findall(book_text(path).lower())
        found = Counter(w for w in words if len(w) > 4 and (w.endswith("eth") or w.endswith("est")))
        print(f"{path}: {len(words)} words, {len(found)} distinct -eth/-est words")
        counts += found
    with open(OUT, "w") as f:
        for word, n in counts.most_common():
            f.write(f"{word}\t{n}\n")
    print(f"wrote {OUT}: {len(counts)} words")


if __name__ == "__main__":
    main()
