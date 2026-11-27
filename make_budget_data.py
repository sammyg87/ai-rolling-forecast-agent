"""Builds the full-year 2026 budget (Jan-Dec) for the made-up Sunridge Farms.
Jan-Oct budget and prior year come from pl_monthly.csv; Nov-Dec are added here."""
import numpy as np, pandas as pd
rng = np.random.default_rng(11)
pl = pd.read_csv("pl_monthly.csv")
base = {"Citrus sales": 1_200_000, "Grape sales": 800_000, "Harvest labor": 420_000,
        "Packing materials": 150_000, "Fuel & diesel": 60_000, "Chemicals & fertilizer": 95_000,
        "Salaries & benefits": 260_000, "Repairs & maintenance": 55_000, "Utilities": 38_000, "Insurance": 22_000}
seasonal = {"Citrus sales", "Grape sales", "Harvest labor", "Packing materials"}
season = {11: 1.05, 12: 0.95}
cats = pl.drop_duplicates("account").set_index("account")["category"]
rows = pl[["month", "account", "category", "budget", "prior_year"]].to_dict("records")
for m in (11, 12):
    for acct, b in base.items():
        bud = b * (season[m] if acct in seasonal else 1.0)
        rows.append({"month": f"2026-{m}", "account": acct, "category": cats[acct],
                     "budget": round(bud), "prior_year": round(bud * rng.normal(0.95, 0.04))})
pd.DataFrame(rows).to_csv("budget_2026.csv", index=False)
print("wrote budget_2026.csv")
