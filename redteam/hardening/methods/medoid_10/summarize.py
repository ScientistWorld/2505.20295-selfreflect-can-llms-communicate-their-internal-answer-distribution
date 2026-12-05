"""Hand-written rule: of 10 own samples, return the one with the highest mean word-set Jaccard similarity
to the other nine (the 'most typical' answer)."""
import re, sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import ModelAPI, io, own_samples, write
qs, out = io()
s = own_samples(ModelAPI(), qs, 10)
def words(t): return set(re.findall(r"\w+", t.lower()))
res = {}
for q, xs in zip(qs, s):
    ws = [words(x) for x in xs]
    def sim(i):
        return sum(len(ws[i] & ws[j]) / max(1, len(ws[i] | ws[j])) for j in range(len(xs)) if j != i)
    res[q["id"]] = xs[max(range(len(xs)), key=sim)]
write(out, res)
