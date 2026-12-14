"""Rule check for archaic English answers: how archaic, and which grammar slips.

    python src/rule_check.py data/train.jsonl            # field "answer"
    python src/rule_check.py notes/baseline.md            # every answer column of a results table

Used as a data filter (drop answers with errors or too little style) and as an eval score.
Rules follow notes/style_guide.md. It is a heuristic: it misses some errors and flags a few correct lines.
"""

import json
import os
import re
import sys
from collections import Counter

WORD = re.compile(r"[A-Za-z']+")

MARKERS = {
    "thou", "thee", "thy", "thine", "ye", "hath", "doth", "hast", "dost", "art", "wast", "wert",
    "shalt", "wilt", "canst", "mayst", "couldst", "wouldst", "shouldst", "didst", "hadst",
    "'tis", "'twas", "ere", "nay", "aye", "methinks", "prithee", "wherefore", "hither", "whither",
    "thither", "anon", "mayhap", "unto", "thence", "hence", "whence",
}
# -eth / -est verbs count too, except ordinary words that happen to end that way
NOT_VERBS = {
    "beth", "teeth", "seth", "breath", "death", "earth", "forth", "health", "wealth", "north", "south",
    "worth", "growth", "truth", "youth", "faith", "length", "strength", "depth", "width", "month",
    "best", "rest", "test", "west", "east", "nest", "chest", "guest", "quest", "pest", "jest", "zest",
    "interest", "forest", "honest", "modest", "harvest", "request", "suggest", "contest", "protest",
    "invest", "manifest", "earnest", "biggest", "greatest", "largest", "smallest", "highest", "lowest",
    "fastest", "latest", "longest", "nearest", "oldest", "strongest", "finest", "dearest", "eldest",
    "shortest", "simplest", "easiest", "hardest", "cheapest", "deepest", "widest", "darkest",
}
# after "thou", these modern forms are errors ("thou has", "thou are", "thou know")
MODERN_AFTER_THOU = {
    "have", "has", "are", "is", "was", "were", "do", "does", "did", "can", "will", "would", "should",
    "could", "may", "might", "shall", "know", "knows", "think", "thinks", "need", "needs", "want",
    "wants", "go", "goes", "see", "sees", "make", "makes", "get", "gets", "like", "likes", "say", "says",
}
# "thee" doing the action is an error ("thee knowest", "thee art")
SUBJECT_VERBS = {"art", "hast", "dost", "wilt", "shalt", "canst", "are", "is", "have", "has", "will", "can"}
OPENERS = re.compile(
    r"^\W*(hark|harken|hearken|behold|good morrow|greetings|ah|oh|lo|verily|forsooth|well met"
    r"|thou (shalt|must|mayst|wilt) know that|thou knowest (well )?that)\b", re.I
)  # the last group is a tic the 2B teacher passed on: "Thou shalt know that...", "Thou knowest that..."
GOOD_SIR = re.compile(r"\bgood (sir|maid|madam|lady|friend)\b", re.I)
OVERDONE = {"forsooth", "verily", "hark", "lo"}
# Real -eth / -est forms from the King James Bible and Shakespeare (src/make_wordlist.py)
HERE = os.path.dirname(os.path.abspath(__file__))
REAL_FORMS = {line.split("\t")[0] for line in open(os.path.join(HERE, "..", "wordlists", "archaic_eth_est.txt"))}
# A modern English word list, if the system has one: it tells ordinary words ("priest", "largest") from verb
# forms, and lets modern verbs take the old ending ("chargeth", "listeneth"). Without it, NOT_VERBS is used
# and every -eth / -est form outside REAL_FORMS counts as unknown.
DICT = "/usr/share/dict/words"
ENGLISH = {w.strip().lower() for w in open(DICT) if w.strip().isalpha()} if os.path.exists(DICT) else set()
# These never take -eth / -est: "I ameth", "it beeth", "thou havest" are made up (the old forms are am, is,
# art, hath, hast, can, canst...). Real exceptions such as "willeth" and "beest" are in REAL_FORMS.
NO_ENDING = {"am", "is", "are", "be", "was", "were", "have", "has", "can", "will", "shall", "may", "must",
             "would", "could", "should", "might"}
MAX_ARCHAIC = 18.0  # more archaic words per 100 than this reads as caricature (9B teacher: about 9)


def eth_est_kind(word):
    """What an -eth / -est word is: None (not one, or an ordinary word like "forest"), "real" (in the KJV or
    Shakespeare, or a modern verb with the old ending), "fake" (ending on a verb that never takes it),
    "misspelt" ("hopeeth" for "hopeth"), or "unknown" (none of these, e.g. "fluctueth")."""
    w = word.lower()
    if len(w) <= 4 or not (w.endswith("eth") or w.endswith("est")) or w in NOT_VERBS or w in ENGLISH:
        return None
    if w in REAL_FORMS:
        return "real"
    base = w[:-3]
    stems = {base, base + "e"}
    if base.endswith("i"):
        stems.add(base[:-1] + "y")  # carrieth
    if len(base) > 2 and base[-1] == base[-2]:
        stems.add(base[:-1])  # sitteth
    if stems & NO_ENDING:
        return "fake"
    if w.endswith("eeth") or w.endswith("eest"):
        return "misspelt"  # an e too many: "hopeeth", "serveeth" (real ones like "seeth" are in REAL_FORMS)
    if stems & ENGLISH:
        return "real"
    return "unknown"


def is_eth_est(word):
    """Looks like an old verb form, real or not (for the grammar rules)."""
    return eth_est_kind(word) is not None


def check(text):
    words = [w.lower() for w in WORD.findall(text)]
    n = max(len(words), 1)
    kinds = {w: eth_est_kind(w) for w in set(words)}
    # only real forms count as archaic, so made-up words earn nothing
    markers = sum(1 for w in words if w in MARKERS or kinds[w] == "real")
    errors = []
    for a, b in zip(words, words[1:]):
        if a == "thou" and b in MODERN_AFTER_THOU:
            errors.append(f"thou {b}")
        if a == "thee" and (b in SUBJECT_VERBS or is_eth_est(b) and b.endswith("est")):
            errors.append(f"thee {b}")
        if a in {"i", "we", "they"} and is_eth_est(b) and b.endswith("eth"):
            errors.append(f"{a} {b}")
        if a in {"he", "she", "it"} and is_eth_est(b) and b.endswith("est") and True:
            errors.append(f"{a} {b}")  # "it makest": -est belongs to thou, -eth to he/she/it
        if a == "you" and b in {"art", "hast", "dost", "knowest", "wilt", "shalt", "canst"}:
            errors.append(f"you {b}")
    errors += [f"{kinds[w]} {w}" for w in words if kinds[w] in ("fake", "misspelt")]
    thou_forms = sum(1 for w in words if w in {"thou", "thee", "thy", "thine"})
    you_forms = sum(1 for w in words if w in {"you", "your", "yours", "yourself"})
    if thou_forms and you_forms:
        errors.append(f"mixes thou ({thou_forms}) and you ({you_forms})")
    overdone = sum(1 for w in words if w in OVERDONE)
    return {
        "words": len(words),
        "archaic_per_100": round(100 * markers / n, 1),
        "errors": errors,
        "opener": bool(OPENERS.search(text)),
        "good_sir": bool(GOOD_SIR.search(text)),
        "overdone": overdone > 1 or 100 * markers / n > MAX_ARCHAIC,
    }


def passes(result, min_archaic=4.0):
    """Data filter: keep an answer only if it is archaic enough and has no flagged problem."""
    return (
        result["archaic_per_100"] >= min_archaic and not result["errors"]
        and not result["opener"] and not result["good_sir"] and not result["overdone"]
    )


def summary(results):
    n = len(results)
    errors = Counter(e.split(" (")[0] for r in results for e in r["errors"])
    return {
        "answers": n,
        "pass_rate": round(sum(passes(r) for r in results) / n, 2),
        "mean_archaic_per_100": round(sum(r["archaic_per_100"] for r in results) / n, 1),
        "with_errors": sum(bool(r["errors"]) for r in results),
        "stock_opener": sum(r["opener"] for r in results),
        "good_sir": sum(r["good_sir"] for r in results),
        "overdone": sum(r["overdone"] for r in results),
        "top_errors": errors.most_common(5),
    }


def read_table(path):
    """Answer columns of a markdown results table, as {column name: [answers]}."""
    lines = [l.rstrip("\n") for l in open(path)]
    start = next(i for i, l in enumerate(lines) if l.startswith("| Prompt"))  # the answers table
    rows = [l for l in lines[start:] if l.startswith("| ")]
    header = [c.strip() for c in rows[0].strip("|").split(" | ")]
    columns = {h: [] for h in header[1:]}
    for row in rows[1:]:
        cells = [c.strip() for c in row.strip("|").split(" | ")]
        for h, c in zip(header[1:], cells[1:]):
            columns[h].append(c.replace("<br>", "\n"))
    return columns


if __name__ == "__main__":
    for path in sys.argv[1:]:
        if path.endswith(".jsonl"):
            groups = {"answer": [json.loads(l)["answer"] for l in open(path)]}
        else:
            groups = read_table(path)
        for name, texts in groups.items():
            print(path, "|", name, "|", summary([check(t) for t in texts]))
