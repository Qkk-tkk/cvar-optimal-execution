"""Leave one trading date out of paired empirical expected shortfall estimates."""
import csv
from collections import defaultdict
from math import ceil
from pathlib import Path

def tail(costs, confidence):
    mass = len(costs) * (1 - confidence)
    ranked = sorted(costs, reverse=True)
    return sum(x * min(1, max(0, mass-i)) for i, x in enumerate(ranked[:ceil(mass)])) / mass

def main():
    groups = defaultdict(lambda: defaultdict(dict))
    for row in csv.DictReader(Path("results/daily.csv").open()):
        if row["case"] == "historical":
            groups[row["symbol"], row["size"]][row["date"]][row["strategy"]] = float(row["penalized_bp"])
    with open("results/tail_stability.csv","w",newline="") as out:
        w = csv.writer(out)
        w.writerow(["symbol","size","confidence","paired_days","delta_bp","omit_min","omit_max","positive_omissions"])
        for (symbol,size), pairs in sorted(groups.items()):
            assert len(pairs) == 30
            for confidence in (.80,.90,.95):
                def difference(omit):
                    rows = [r for d,r in pairs.items() if d != omit]
                    return tail([r["CVaR paths"] for r in rows],confidence)-tail([r["Historical VWAP"] for r in rows],confidence)
                omissions = [difference(d) for d in pairs]
                w.writerow([symbol,size,confidence,len(pairs),round(difference(None),3),round(min(omissions),3),round(max(omissions),3),sum(v>0 for v in omissions)])
if __name__ == "__main__":
    main()
