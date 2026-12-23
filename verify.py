"""Independent checks on saved predictions. Uses only Python's standard library."""
import csv
from collections import Counter,defaultdict
from pathlib import Path
root = Path(__file__).resolve().parent / "results"
def rows(name):
    with (root/name).open(newline="") as f:
        return list(csv.DictReader(f))
data = rows("predictions.csv")
assert len(data)==11500
groups = defaultdict(set)
for r in data:
    groups[r["group"]].add((r["fold"],r["source_class"]))
    assert int(r["target"]) == (r["source_class"]=="1")
assert len(groups)==500 and all(len(v)==1 for v in groups.values())
assert set(Counter(r["group"] for r in data).values())=={23}
assert Counter(r["fold"] for r in data)==dict.fromkeys("12345",2300)
for m in rows("metrics.csv"):
    subset = [r for r in data if m["fold"] in ("All",r["fold"])]
    counts = Counter(r["target"]+r[m["model"]] for r in subset)
    tn,fp,fn,tp = [counts[k] for k in ("00","01","10","11")]
    assert [tn,fp,fn,tp] == [int(m[k]) for k in ("TN","FP","FN","TP")]
    assert abs(float(m["F1"])-2*tp/(2*tp+fp+fn))<1e-10
errors = [r for r in data if r["Combined"]!=r["target"]]
print("Errors by original class:",Counter(r["source_class"] for r in errors))
for y in "01":
    c = Counter(r["group"] for r in errors if r["target"]==y)
    print("Target",y,"groups with errors",len(c),"largest counts",c.most_common(5))
assert len(errors)==242
print("Reference run verified.")
