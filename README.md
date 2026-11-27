# AI Rolling Forecast Agent

An AI agent that updates the **full-year forecast** from the latest actuals, chooses a forecasting method for each account and says why, and explains **what changed since last month's forecast**.

Built by **Samuel Gonzalez**, Farm Analyst moving into FP&A. Companion to my AI Flash Report Agent (see my GitHub profile).

---

## The problem

Every month, FP&A rolls the forecast forward: swap in new actuals, decide how each line will land for the rest of the year, and explain to leadership why the outlook moved. The judgment calls matter most. Is a cost spike a one-off, or a new run rate? Is a revenue miss timing, or a trend? Writing up the reasoning takes hours.

## How it works

This is an **agent loop with tool use**. The AI investigates and decides, code does every calculation, and a guardrail checks the final write-up.

```
Actuals + full-year budget
        │
        ▼
┌───────────────────────────── agent loop ─────────────────────────────┐
│  Claude ──calls──► get_account_history(account)   → monthly trend    │
│  Claude ──calls──► set_forecast_method(account,   → code computes    │
│                      method, rationale)              the numbers     │
│  …repeats for every account until done                               │
└──────────────────────────────────────────────────────────────────────┘
        │
        ▼
Full-year P&L vs budget, prior year, and LAST forecast (memory)
        │
        ▼
Claude writes commentary ──► guardrail flags any $ figure not in the data ──► report
```

**Forecast methods the agent chooses from:**

| Method | Logic | When to use |
|---|---|---|
| `budget` | Remaining months = budget | Account tracking on plan |
| `ytd_ratio` | Remaining budget × YTD actual/budget | Steady, persistent gap |
| `recent_ratio` | Remaining budget × last N months actual/budget | Something changed recently and should carry forward |
| `prior_year_trend` | Remaining prior year × YTD actual/prior year | Last year's pattern is the better guide |

**Agentic features**
- **Tool use:** the model looks up data and records decisions through tools; it never does arithmetic.
- **Autonomous multi-step reasoning:** it works through every account by itself.
- **Error recovery:** a bad tool call returns an error the agent can correct, and any skipped account falls back to a default method.
- **Memory:** each run saves its forecast, so the next run can explain what changed.
- **Guardrail:** every dollar figure in the commentary is checked against the computed data.

## Sample output (actuals through October 2026, fictional data)

**Full-year 2026 P&L**

| Line | FY Forecast | FY Budget | Var vs Budget | Prior Year | Prev Forecast | Change |
|---|---:|---:|---:|---:|---:|---:|
| Revenue | $23.65M | $23.80M | -$151K | $22.63M | $23.61M | $37K |
| Cost of sales | $8.73M | $8.64M | $84K | $8.16M | $8.58M | $145K |
| Gross margin | $14.92M | $15.16M | -$234K | $14.47M | $15.03M | -$108K |
| Operating expenses | $4.51M | $4.50M | $9K | $4.26M | $4.48M | $24K |
| Operating income | $10.41M | $10.66M | -$243K | $10.21M | $10.55M | -$132K |

**The agent's judgment calls (selected)**

| Account | Method chosen | Agent's reasoning |
|---|---|---|
| Fuel & diesel | recent_ratio (2 months) | On plan through August, then +18% and +27% in Sep/Oct, which points to a price step-change that should carry forward. |
| Repairs & maintenance | budget | Nine months near plan; the October +42% looks like a one-off repair event, not a trend. |
| Citrus sales | budget | Within ~1% of plan YTD; the October -7% miss is a single-month outlier. |
| Packing materials | ytd_ratio | Small but steady ~1% overrun across most months suggests a persistent gap. |

**AI commentary** _(written by the agent; every figure passed the guardrail check)_

> **Headline:** Full-year operating income is forecast at **$10.4M**, which is **$243.1K below budget** ($10.7M) and **$131.7K below the September forecast** ($10.5M).
>
> **What changed since the last forecast**
> - **Grape sales: +$138.3K.** On plan YTD with swings both ways and no trend. Full year $9.5M, essentially at budget.
> - **Citrus sales: -$100.8K.** October missed plan by about 7%, treated as a one-off after months near plan, so Nov–Dec stays at budget. Full year $14.1M, $167.3K under budget.
> - **Harvest labor: +$93.5K.** October spiked about 14% over budget, seen as isolated, so the remaining months stay at budget.
> - **Fuel & diesel: +$43.2K.** Up 18% and 27% over plan in Sep and Oct, read as a price step-change and carried forward. Full year $776.9K vs a $720.0K budget.
> - **Repairs & maintenance: +$23.1K.** October ran about 42% over plan, which looks like a one-off repair event.
>
> **Risks and opportunities to confirm with owners**
> 1. **Fuel (operations):** Is the price increase permanent? If it eases, there is upside. If it keeps rising, the forecast is light.
> 2. **Citrus (sales):** Was October a timing or volume blip? Can Nov–Dec hit the $2.4M assumed?
> 3. **Harvest labor and repairs (operations):** Were October's spikes truly one-offs? Any carryover adds cost to a forecast that assumes budget.

See [`forecast_report_2026-10.md`](forecast_report_2026-10.md) for the full report.

## Run it yourself

```bash
pip3 install anthropic pandas
export ANTHROPIC_API_KEY="your-key"

python3 rolling_forecast_agent.py --as-of 2026-09   # first forecast (saved as memory)
python3 rolling_forecast_agent.py --as-of 2026-10   # next month: explains what changed
python3 rolling_forecast_agent.py --no-ai           # simple rule-based methods, no API key needed
```

Outputs: `forecast_report_<month>.md` (the report) and `forecast_<month>.json` (the agent's memory).

## Files

| File | What it is |
|---|---|
| `rolling_forecast_agent.py` | The agent: tool-use loop, forecast math, memory, commentary, guardrail |
| `pl_monthly.csv` | Monthly actuals, budget and prior year, Jan–Oct 2026, for **Sunridge Farms**, a made-up company |
| `budget_2026.csv` | Full-year 2026 budget and prior year (Jan–Dec) |
| `make_budget_data.py` | Builds the full-year budget file |
| `forecast_report_2026-10.md` | Example output |

> All data is fictional. No real company figures are used.

## What I'd add next

- Scenario runs (base, upside, downside) with the agent explaining what drives the range
- Driver-based forecasting for revenue (acres × yield × price)
- An evaluation set: back-test the agent's method choices against what actually happened

## Tech

Python · pandas · Claude API (tool use) · Markdown output
