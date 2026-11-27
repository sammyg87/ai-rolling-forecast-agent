"""
Rolling Forecast Agent
----------------------
Updates the full-year forecast from the latest actuals and explains what changed.

How it works (an agent loop with tools):
  1. Claude investigates each account with a tool that returns its history.
  2. Claude picks a forecast METHOD per account (and says why) with a second tool.
     Code, not the AI, turns that method into numbers.
  3. Code builds the full-year forecast and compares it to budget, prior year
     and the LAST forecast this agent saved (its memory).
  4. Claude writes the commentary from those numbers; a guardrail flags any
     dollar figure that isn't in the data.

Usage:
  pip3 install anthropic pandas
  export ANTHROPIC_API_KEY=sk-ant-...
  python3 rolling_forecast_agent.py --as-of 2026-09     # first run (no prior forecast yet)
  python3 rolling_forecast_agent.py --as-of 2026-10     # second run: explains what changed
  python3 rolling_forecast_agent.py --no-ai             # simple rules instead of Claude
"""

import argparse
import glob
import json
import os
import re

import pandas as pd

ACTUALS_FILE = "pl_monthly.csv"     # month, account, category, actual, budget, prior_year
BUDGET_FILE = "budget_2026.csv"     # month, account, category, budget, prior_year (all 12 months)
MODEL = "claude-sonnet-5-5"
MAX_AGENT_TURNS = 40
COSTS = {"Cost of sales", "Operating expenses"}
LINES = ["Revenue", "Cost of sales", "Gross margin", "Operating expenses", "Operating income"]

METHODS = {
    "budget": "Remaining months = budget. Use when the account is tracking on plan.",
    "ytd_ratio": "Remaining budget x (YTD actual / YTD budget). Use for a steady, persistent gap vs plan.",
    "recent_ratio": "Remaining budget x (last N months actual / budget). Use when something changed recently "
                    "(e.g. a price jump) and the trend should carry forward. Needs n_months (1-6).",
    "prior_year_trend": "Remaining prior-year months x (YTD actual / YTD prior year). Use when last year's "
                        "pattern is a better guide than the budget.",
}


# ---------------- data ----------------
class Data:
    def __init__(self, as_of: str | None):
        act = pd.read_csv(ACTUALS_FILE)
        self.budget = pd.read_csv(BUDGET_FILE)
        self.as_of = as_of or act["month"].max()
        self.actuals = act[act["month"] <= self.as_of]
        if self.actuals.empty:
            raise SystemExit(f"No actuals on or before {self.as_of}")
        self.remaining = sorted(m for m in self.budget["month"].unique() if m > self.as_of)
        self.accounts = list(self.budget.drop_duplicates("account")["account"])
        self.category = self.budget.drop_duplicates("account").set_index("account")["category"].to_dict()

    def history(self, account: str) -> dict:
        a = self.actuals[self.actuals["account"] == account]
        b = self.budget[(self.budget["account"] == account) & (self.budget["month"].isin(self.remaining))]
        if a.empty:
            return {"error": f"Unknown account '{account}'. Valid: {self.accounts}"}
        return {
            "account": account,
            "category": self.category[account],
            "as_of": self.as_of,
            "actual_months": [{"month": r.month, "actual": int(r.actual), "budget": int(r.budget),
                               "prior_year": int(r.prior_year),
                               "var_pct": round((r.actual / r.budget - 1) * 100, 1)} for r in a.itertuples()],
            "remaining_months": [{"month": r.month, "budget": int(r.budget), "prior_year": int(r.prior_year)}
                                 for r in b.itertuples()],
            "ytd_actual_vs_budget_pct": round((a.actual.sum() / a.budget.sum() - 1) * 100, 1),
            "ytd_actual_vs_prior_year_pct": round((a.actual.sum() / a.prior_year.sum() - 1) * 100, 1),
        }

    def apply_method(self, account: str, method: str, n_months: int | None = None) -> dict:
        """The math. The AI picks the method; this function does the arithmetic."""
        a = self.actuals[self.actuals["account"] == account]
        rem = self.budget[(self.budget["account"] == account) & (self.budget["month"].isin(self.remaining))]
        if a.empty:
            raise ValueError(f"Unknown account '{account}'")
        if method == "budget":
            factor, base = 1.0, rem["budget"]
        elif method == "ytd_ratio":
            factor, base = a.actual.sum() / a.budget.sum(), rem["budget"]
        elif method == "recent_ratio":
            n = int(n_months or 3)
            if not 1 <= n <= 6:
                raise ValueError("n_months must be 1-6")
            last = a.sort_values("month").tail(n)
            factor, base = last.actual.sum() / last.budget.sum(), rem["budget"]
        elif method == "prior_year_trend":
            factor, base = a.actual.sum() / a.prior_year.sum(), rem["prior_year"]
        else:
            raise ValueError(f"Unknown method '{method}'. Use one of {list(METHODS)}")
        months = {m: round(float(v) * factor) for m, v in zip(rem["month"], base)}
        return {"factor": round(float(factor), 4), "remaining_forecast": months}


# ---------------- agent: choose a method per account ----------------
TOOLS = [
    {
        "name": "get_account_history",
        "description": "Get one account's monthly actual vs budget vs prior year so far this year, "
                       "plus budget and prior year for the months still to forecast.",
        "input_schema": {"type": "object", "properties": {"account": {"type": "string"}},
                         "required": ["account"]},
    },
    {
        "name": "set_forecast_method",
        "description": "Choose how to forecast the remaining months for one account. Code does the math "
                       "and returns the resulting numbers. Methods: "
                       + " | ".join(f"{k}: {v}" for k, v in METHODS.items()),
        "input_schema": {
            "type": "object",
            "properties": {
                "account": {"type": "string"},
                "method": {"type": "string", "enum": list(METHODS)},
                "n_months": {"type": "integer", "minimum": 1, "maximum": 6,
                             "description": "Only for recent_ratio."},
                "rationale": {"type": "string", "description": "One sentence: why this method fits."},
            },
            "required": ["account", "method", "rationale"],
        },
    },
]


def choose_methods_with_claude(data: Data) -> dict:
    import anthropic

    client = anthropic.Anthropic()
    choices: dict[str, dict] = {}
    messages = [{"role": "user", "content": f"""You are an FP&A analyst updating the full-year rolling
forecast for a farming company. Actuals are in through {data.as_of}; forecast {', '.join(data.remaining)}.

For EVERY account below: call get_account_history, study the pattern (steady gap vs plan,
recent change, or on plan), then call set_forecast_method with the best method and a
one-sentence rationale. Never compute forecast numbers yourself.

Accounts: {json.dumps(data.accounts)}

When every account has a method, reply with the word DONE."""}]

    for _ in range(MAX_AGENT_TURNS):
        resp = client.messages.create(model=MODEL, max_tokens=4000, tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            break
        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            try:
                if block.name == "get_account_history":
                    out = data.history(block.input["account"])
                else:
                    acct = block.input["account"]
                    calc = data.apply_method(acct, block.input["method"], block.input.get("n_months"))
                    choices[acct] = {"method": block.input["method"], "n_months": block.input.get("n_months"),
                                     "rationale": block.input.get("rationale", ""), **calc}
                    out = {"saved": True, **calc}
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(out)})
            except Exception as e:  # tell the agent what went wrong so it can fix it
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": f"Error: {e}", "is_error": True})
        messages.append({"role": "user", "content": results})

    # Safety net: any account the agent skipped gets a default method
    for acct in data.accounts:
        if acct not in choices:
            choices[acct] = {"method": "ytd_ratio", "n_months": None,
                             "rationale": "Default: agent did not choose a method.",
                             **data.apply_method(acct, "ytd_ratio")}
    return choices


def choose_methods_by_rules(data: Data) -> dict:
    """Simple non-AI version for testing (--no-ai)."""
    choices = {}
    for acct in data.accounts:
        h = data.history(acct)
        recent = [m["var_pct"] for m in h["actual_months"][-2:]]
        if all(abs(v) >= 8 for v in recent):
            method, n, why = "recent_ratio", 2, "Last 2 months both off budget by 8%+."
        elif abs(h["ytd_actual_vs_budget_pct"]) < 2:
            method, n, why = "budget", None, "Tracking within 2% of budget YTD."
        else:
            method, n, why = "ytd_ratio", None, "Steady gap vs budget YTD."
        choices[acct] = {"method": method, "n_months": n, "rationale": why, **data.apply_method(acct, method, n)}
    return choices


# ---------------- build the full-year view ----------------
def full_year(data: Data, choices: dict) -> pd.DataFrame:
    rows = []
    for acct in data.accounts:
        a = data.actuals[data.actuals["account"] == acct]
        b = data.budget[data.budget["account"] == acct]
        fc_rem = sum(choices[acct]["remaining_forecast"].values())
        rows.append({
            "account": acct, "category": data.category[acct],
            "ytd_actual": int(a.actual.sum()),
            "remaining_forecast": int(fc_rem),
            "full_year_forecast": int(a.actual.sum() + fc_rem),
            "full_year_budget": int(b.budget.sum()),
            "full_year_prior_year": int(b.prior_year.sum()),
            "method": choices[acct]["method"] + (f" ({choices[acct]['n_months']}m)" if choices[acct].get("n_months") else ""),
            "rationale": choices[acct]["rationale"],
        })
    df = pd.DataFrame(rows)
    df["var_vs_budget"] = df.full_year_forecast - df.full_year_budget
    df["var_pct"] = (df.var_vs_budget / df.full_year_budget * 100).round(1)
    return df


def pnl(df: pd.DataFrame, col: str) -> dict:
    t = lambda c: float(df.loc[df.category == c, col].sum())
    rev, cos, opx = t("Revenue"), t("Cost of sales"), t("Operating expenses")
    return {"Revenue": rev, "Cost of sales": cos, "Gross margin": rev - cos,
            "Operating expenses": opx, "Operating income": rev - cos - opx}


def load_previous_forecast(as_of: str) -> dict | None:
    """The agent's memory: the most recent forecast saved BEFORE this as-of month."""
    files = sorted(f for f in glob.glob("forecast_*.json") if f[9:16] < as_of)
    if not files:
        return None
    with open(files[-1]) as f:
        return json.load(f)


# ---------------- commentary + guardrail ----------------
def write_commentary(facts: dict) -> str:
    import anthropic

    client = anthropic.Anthropic()
    prompt = f"""You are an FP&A analyst. Write the rolling forecast update for leadership of a farming company.

Rules:
- Use ONLY numbers in the JSON. Never calculate new ones.
- Round to $K or $M with one decimal.
- Start with the headline: full-year operating income forecast vs budget{" and vs the previous forecast" if facts.get("previous") else ""}.
- {"Then explain WHAT CHANGED since the previous forecast (biggest account moves) and why, based on the methods and rationales." if facts.get("previous") else "Then explain the biggest account gaps vs budget for the full year and the method behind each."}
- Then 2-3 risks or opportunities for the rest of the year, phrased as things to confirm with owners.
- Plain business English, under 250 words, Markdown.

DATA:
{json.dumps(facts, indent=1)}"""
    resp = client.messages.create(model=MODEL, max_tokens=1200, messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in resp.content if b.type == "text")


def unverified_figures(text: str, facts: dict) -> list[str]:
    known = []

    def walk(x):
        if isinstance(x, dict):
            [walk(v) for v in x.values()]
        elif isinstance(x, list):
            [walk(v) for v in x]
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            known.append(abs(float(x)))
    walk(facts)
    bad = []
    for m in re.finditer(r"\$\s?([\d,.]+)\s?([KkMm]?)", text):
        try:
            val = float(m.group(1).replace(",", "").rstrip("."))
        except ValueError:
            continue
        mult = {"k": 1e3, "m": 1e6}.get(m.group(2).lower(), 1)
        val *= mult
        tol = max(0.5 * mult, val * 0.06)
        if not any(abs(val - k) <= tol for k in known):
            bad.append(m.group(0))
    return sorted(set(bad))


# ---------------- report ----------------
def money(x):
    x = round(x / 1e6, 2) * 1e6 if abs(x) >= 1e6 else round(x / 1e3) * 1e3
    s = "-" if x < 0 else ""
    x = abs(x)
    return f"{s}${x/1e6:,.2f}M" if x >= 1e6 else f"{s}${x/1e3:,.0f}K"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", help="Last month of actuals to use, e.g. 2026-09")
    ap.add_argument("--no-ai", action="store_true")
    args = ap.parse_args()

    data = Data(args.as_of)
    print(f"Forecasting {', '.join(data.remaining)} using actuals through {data.as_of}...")
    choices = choose_methods_by_rules(data) if args.no_ai else choose_methods_with_claude(data)
    df = full_year(data, choices)

    fc, bud, py = pnl(df, "full_year_forecast"), pnl(df, "full_year_budget"), pnl(df, "full_year_prior_year")
    prev = load_previous_forecast(data.as_of)
    prev_pnl = prev["pnl_forecast"] if prev else None
    prev_acct = {r["account"]: r["full_year_forecast"] for r in prev["accounts"]} if prev else {}

    accounts = df.to_dict("records")
    for r in accounts:
        if r["account"] in prev_acct:
            r["change_vs_previous_forecast"] = r["full_year_forecast"] - prev_acct[r["account"]]

    facts = {
        "as_of": data.as_of, "forecast_months": data.remaining,
        "pnl_forecast": fc, "pnl_budget": bud, "pnl_prior_year": py,
        "operating_income_var_vs_budget": fc["Operating income"] - bud["Operating income"],
        "accounts": accounts,
    }
    if prev:
        facts["previous"] = {"as_of": prev["as_of"], "pnl_forecast": prev_pnl,
                             "operating_income_change": fc["Operating income"] - prev_pnl["Operating income"]}

    # memory for next month
    with open(f"forecast_{data.as_of}.json", "w") as f:
        json.dump(facts, f, indent=1)

    commentary, warning = "_AI commentary skipped (--no-ai)._", ""
    if not args.no_ai:
        commentary = write_commentary(facts)
        bad = unverified_figures(commentary, facts)
        if bad:
            warning = f"\n> ⚠️ **Check these figures** — they don't match the data: {', '.join(bad)}\n"

    head = "| Line | FY Forecast | FY Budget | Var vs Budget | Prior Year |" + (" Prev Forecast | Change |" if prev else "")
    sep = "|---|---:|---:|---:|---:|" + ("---:|---:|" if prev else "")
    lines = [head, sep]
    for l in LINES:
        row = f"| {l} | {money(fc[l])} | {money(bud[l])} | {money(fc[l]-bud[l])} | {money(py[l])} |"
        if prev:
            row += f" {money(prev_pnl[l])} | {money(fc[l]-prev_pnl[l])} |"
        lines.append(row)

    acct_lines = ["| Account | YTD Actual | Rest of Year | FY Forecast | FY Budget | Var | Method | Why |",
                  "|---|---:|---:|---:|---:|---:|---|---|"]
    for r in sorted(accounts, key=lambda r: abs(r["var_vs_budget"]), reverse=True):
        acct_lines.append(f"| {r['account']} | {money(r['ytd_actual'])} | {money(r['remaining_forecast'])} | "
                          f"{money(r['full_year_forecast'])} | {money(r['full_year_budget'])} | "
                          f"{money(r['var_vs_budget'])} ({r['var_pct']}%) | {r['method']} | {r['rationale']} |")

    report = f"""# Rolling Forecast — actuals through {data.as_of}

## Commentary
{commentary}
{warning}
## Full-year 2026 P&L
{chr(10).join(lines)}

## By account (biggest gaps first)
{chr(10).join(acct_lines)}

_Forecast months: {', '.join(data.remaining)}. {"Compared with forecast as of " + prev["as_of"] + "." if prev else "No previous forecast found — run an earlier month first to see changes."}_
"""
    out = f"forecast_report_{data.as_of}.md"
    with open(out, "w") as f:
        f.write(report)
    print(report)
    print(f"Saved {out} and forecast_{data.as_of}.json")


if __name__ == "__main__":
    main()
