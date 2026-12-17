"""Write results/ablation.md from results/ablation.csv (dev leave-one-out 'final' score per technique)."""
import pandas as pd

d = pd.read_csv("results/ablation.csv")
rows = []
for m in ("lr", "rf"):
    x = d[d.model == m]
    for _, r in x[x.setting.str.startswith("only ")].iterrows():
        g = r.setting.split()[-1]
        rows.append(dict(group=g, model=m, only=r.final,
                         all_minus=float(x[x.setting == f"all minus {g}"].final.iloc[0])))
t = pd.DataFrame(rows).pivot(index="group", columns="model", values=["only", "all_minus"])
t.columns = [f"{a} ({b})" for a, b in t.columns]
t = t.sort_values("only (lr)", ascending=False)
head = d[~d.setting.str.startswith(("only", "all minus"))]
lines = ["# Dev leave-one-out scores (30 labelled cases), MEASURED", "",
         "Score = mean of all-case and contested-case (graphene, apoferritin) macro-F1 x 100, as in the kit.", "",
         "| setting | model | all | contested | final |", "|---|---|---|---|---|"]
lines += [f"| {r.setting} | {r.model} | {r['all']} | {r.contested} | {r.final} |" for _, r in head.iterrows()]
lines += ["", "## Per technique (final score; all groups use the specimen prior)", "",
          "| technique | " + " | ".join(t.columns) + " |", "|---|" + "---|" * len(t.columns)]
lines += [f"| {g} | " + " | ".join(f"{v:.1f}" for v in r.values) + " |" for g, r in t.iterrows()]
lines += ["", "'only X' = that technique's features alone; 'all_minus X' = every technique except X.",
          "One dev case changes the score by about 3-7 points, so differences below ~7 points are within noise."]
open("results/ablation.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
