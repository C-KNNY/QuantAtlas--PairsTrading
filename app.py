import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
import streamlit as st
import yfinance as yf

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Pairs Arbitrage & Fundamental Screener", layout="wide"
)
st.title("📊 Pairs Arbitrage & Fundamental Screener")

# Clickable Table of Contents (jumps directly to section anchors below)
st.markdown(
    "**Jump to:** "
    "[1. Pair & Capital](#1-select-pair-capital) • "
    "[2. Trade Blueprint](#2-trade-blueprint-sizing-hold-time) • "
    "[3. Tiered Fundamental Ratios](#3-fundamental-health-schedules-by-priority-tier) • "
    "[4. Forward Projections](#4-1-year-forward-financial-projections) • "
    "[5. Historical Statements](#5-historical-financial-statements-explorer) • "
    "[6. Z-Score Chart](#6-rolling-30-day-spread-z-score) • "
    "[7. Market Sentiment](#7-overall-market-sentiment-news-breakdown)"
)

# --- 1. PAIR & CAPITAL INPUT BOX ---
with st.container(border=True):
  st.subheader("1. Select Pair & Capital", anchor="1-select-pair-capital")

  preset = st.selectbox(
      "Quick Presets (or choose 'Custom' below):",
      [
          "Custom",
          "US Beverages: KO vs PEP",
          "US Payments: V vs MA",
          "US Chips: NVDA vs AMD",
          "SG Banks: D05.SI (DBS) vs O39.SI (OCBC)",
          "SG Telcos/Transport: Z74.SI (Singtel) vs C6L.SI (SIA)",
      ],
  )

  preset_map = {
      "US Beverages: KO vs PEP": ("KO", "PEP"),
      "US Payments: V vs MA": ("V", "MA"),
      "US Chips: NVDA vs AMD": ("NVDA", "AMD"),
      "SG Banks: D05.SI (DBS) vs O39.SI (OCBC)": ("D05.SI", "O39.SI"),
      "SG Telcos/Transport: Z74.SI (Singtel) vs C6L.SI (SIA)": (
          "Z74.SI",
          "C6L.SI",
      ),
  }
  default_a, default_b = preset_map.get(preset, ("KO", "PEP"))

  col1, col2, col3, col4 = st.columns([1.2, 1.2, 1, 1])
  ticker_a = (
      col1.text_input("Stock A Ticker", value=default_a).strip().upper()
  )
  ticker_b = (
      col2.text_input("Stock B Ticker", value=default_b).strip().upper()
  )
  capital_sgd = col3.number_input(
      "Capital (S$)", min_value=50.0, value=300.0, step=50.0
  )
  lookback = col4.selectbox("Lookback Period", ["1y", "2y", "5y"], index=0)

  include_industry = st.checkbox(
      "Include Industry Peer Median Benchmark (adds ~5–10s to fetch sector"
      " peers)",
      value=True,
  )

  run_btn = st.button(
      "🚀 Run Full Quantamental Analysis",
      type="primary",
      use_container_width=True,
  )


# --- HELPER FUNCTIONS ---
@st.cache_data(ttl=3600)
def get_pair_data(t_a, t_b, period):
  df_a = yf.download(t_a, period=period, progress=False)["Close"].squeeze()
  df_b = yf.download(t_b, period=period, progress=False)["Close"].squeeze()
  df = pd.DataFrame({"A": df_a, "B": df_b}).dropna()

  fx = yf.download("SGD=X", period="5d", progress=False)["Close"].squeeze()
  usd_to_sgd = float(fx.iloc[-1]) if not fx.empty else 1.35
  return df, usd_to_sgd


def calculate_half_life(spread_series):
  """Calculate expected mean-reversion half-life in trading days via Ornstein-Uhlenbeck regression."""
  lag = spread_series.shift(1).dropna()
  delta = spread_series.diff().dropna()
  lag, delta = lag.align(delta, join="inner")
  if len(lag) < 20:
    return np.nan
  res = sm.OLS(delta, sm.add_constant(lag)).fit()
  lam = float(res.params.iloc[1])
  if lam >= 0:
    return np.nan
  return float(-np.log(2) / lam)


@st.cache_data(ttl=3600)
def get_financials(ticker):
  t = yf.Ticker(ticker)
  return t.income_stmt, t.balance_sheet, t.cashflow, t.info


def get_sector_peers(info, ticker_a, ticker_b):
  is_sgx = ticker_a.endswith(".SI") or ticker_b.endswith(".SI")
  sector = (info or {}).get("sector", "")

  if is_sgx:
    if "Financial" in sector:
      peers = ["D05.SI", "O39.SI", "U11.SI"]
    elif "Real Estate" in sector:
      peers = ["C38U.SI", "A17U.SI", "N2IU.SI", "M44U.SI"]
    else:
      peers = ["Z74.SI", "C6L.SI", "S68.SI", "BN4.SI"]
  else:
    sector_peers = {
        "Consumer Defensive": ["KO", "PEP", "MNST", "KDP", "PG"],
        "Financial Services": ["V", "MA", "AXP", "JPM", "PYPL"],
        "Technology": ["NVDA", "AMD", "INTC", "AVGO", "QCOM"],
        "Consumer Cyclical": ["AMZN", "HD", "MCD", "NKE", "SBUX"],
        "Healthcare": ["JNJ", "UNH", "PFE", "ABBV", "MRK"],
        "Communication Services": ["GOOGL", "META", "DIS", "NFLX", "TMUS"],
        "Energy": ["XOM", "CVX", "COP", "SLB", "EOG"],
        "Industrials": ["CAT", "HON", "UPS", "GE", "BA"],
    }
    peers = sector_peers.get(sector, ["AAPL", "MSFT", "GOOGL", "AMZN"])

  combined = list(dict.fromkeys([ticker_a, ticker_b] + peers))[:5]
  return combined, (sector if sector else "Broad Market Peers")


def get_val(df, keys, col_idx=0):
  if df is None or df.empty or df.shape[1] <= col_idx:
    return np.nan
  for k in keys:
    if k in df.index:
      val = df.loc[k].iloc[col_idx]
      if pd.notna(val):
        return float(val)
  return np.nan


def safe_div(num, den):
  if pd.isna(num) or pd.isna(den) or den == 0:
    return np.nan
  return num / den


def compute_tiered_ratios(inc, bs, cf, info):
  """Compute 18 fundamental ratios grouped into 4 distinct priority tiers with LaTeX formulas."""
  rev = get_val(inc, ["Total Revenue", "Operating Revenue"], 0)
  cogs = get_val(inc, ["Cost Of Revenue", "Reconciled Cost Of Revenue"], 0)
  gp = get_val(inc, ["Gross Profit"], 0)
  if pd.isna(gp) and pd.notna(rev) and pd.notna(cogs):
    gp = rev - cogs
  ebit = get_val(inc, ["EBIT", "Operating Income"], 0)
  int_exp = abs(
      get_val(
          inc, ["Interest Expense", "Interest Expense Non Operating"], 0
      )
  )
  pretax = get_val(inc, ["Pretax Income"], 0)
  tax = get_val(inc, ["Tax Provision"], 0)
  ni = get_val(inc, ["Net Income", "Net Income Common Stockholders"], 0)

  eff_tax = safe_div(tax, pretax)
  if pd.isna(eff_tax) or eff_tax < 0 or eff_tax > 0.6:
    eff_tax = 0.21
  nopat = ebit * (1 - eff_tax) if pd.notna(ebit) else np.nan

  ca = get_val(bs, ["Current Assets"], 0)
  cl = get_val(bs, ["Current Liabilities"], 0)
  cl_prev = get_val(bs, ["Current Liabilities"], 1)
  cash = get_val(
      bs,
      [
          "Cash And Cash Equivalents",
          "Cash Cash Equivalents And Short Term Investments",
      ],
      0,
  )
  ar = get_val(bs, ["Receivables", "Accounts Receivable"], 0)
  ar_prev = get_val(bs, ["Receivables", "Accounts Receivable"], 1)
  inv = get_val(bs, ["Inventory"], 0)
  inv_prev = get_val(bs, ["Inventory"], 1)
  ppe = get_val(bs, ["Net PPE", "Properties"], 0)
  ppe_prev = get_val(bs, ["Net PPE", "Properties"], 1)
  ta = get_val(bs, ["Total Assets"], 0)
  ta_prev = get_val(bs, ["Total Assets"], 1)
  tl = get_val(
      bs, ["Total Liabilities Net Minority Interest", "Total Liabilities"], 0
  )
  td = get_val(bs, ["Total Debt"], 0)
  eq = get_val(
      bs, ["Stockholders Equity", "Common Stock Equity", "Total Equity"], 0
  )
  eq_prev = get_val(
      bs, ["Stockholders Equity", "Common Stock Equity", "Total Equity"], 1
  )
  re = get_val(bs, ["Retained Earnings"], 0)

  avg_ta = np.nanmean([ta, ta_prev]) if pd.notna(ta) else np.nan
  avg_eq = np.nanmean([eq, eq_prev]) if pd.notna(eq) else np.nan
  avg_ar = np.nanmean([ar, ar_prev]) if pd.notna(ar) else np.nan
  avg_inv = np.nanmean([inv, inv_prev]) if pd.notna(inv) else np.nan
  avg_ppe = np.nanmean([ppe, ppe_prev]) if pd.notna(ppe) else np.nan
  avg_cl = np.nanmean([cl, cl_prev]) if pd.notna(cl) else np.nan

  noa = (
      (ta - (cash if pd.notna(cash) else 0))
      - ((tl if pd.notna(tl) else 0) - (td if pd.notna(td) else 0))
      if pd.notna(ta)
      else np.nan
  )
  ic = (
      (td if pd.notna(td) else 0)
      + (eq if pd.notna(eq) else 0)
      - (cash if pd.notna(cash) else 0)
      if pd.notna(eq)
      else np.nan
  )
  ocf = get_val(
      cf,
      ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
      0,
  )

  mkt_cap = info.get("marketCap", np.nan) if info else np.nan
  wc = (ca - cl) if (pd.notna(ca) and pd.notna(cl)) else np.nan

  if (
      all(pd.notna(x) for x in [wc, re, ebit, mkt_cap, rev, ta, tl])
      and ta > 0
      and tl > 0
  ):
    z_altman = (
        1.2 * (wc / ta)
        + 1.4 * (re / ta)
        + 3.3 * (ebit / ta)
        + 0.6 * (mkt_cap / tl)
        + 1.0 * (rev / ta)
    )
  else:
    z_altman = np.nan

  quick_num = (ca - (inv if pd.notna(inv) else 0)) if pd.notna(ca) else np.nan

  return [
      {
          "tier": "Tier 1: Distress & Solvency",
          "name": "Altman Z-Score",
          "val": z_altman,
          "fmt": "{:.2f}",
          "latex": r"Z = 1.2\frac{WC}{TA} + 1.4\frac{RE}{TA} + 3.3\frac{EBIT}{TA} + 0.6\frac{MVE}{TL} + 1.0\frac{Sales}{TA}",
          "what": "Composite bankruptcy probability score (< 1.8 = Distress Zone, > 3.0 = Safe Zone).",
          "why": "Never buy the cheap leg of a pair if it faces insolvency—the spread will never mean-revert.",
          "where": "Balance Sheet (WC, RE, TA, TL), Income Statement (EBIT, Sales) & Market Cap.",
      },
      {
          "tier": "Tier 1: Distress & Solvency",
          "name": "Debt-to-Equity (D/E)",
          "val": safe_div(td, eq),
          "fmt": "{:.2f}x",
          "latex": r"\text{D/E} = \frac{\text{Total Debt}}{\text{Shareholders' Equity}}",
          "what": "Measures financial leverage relative to shareholder capital.",
          "why": "Heavily indebted companies suffer sharper drawdowns during interest rate or earnings shocks.",
          "where": "Balance Sheet (Total Debt & Total Stockholders' Equity).",
      },
      {
          "tier": "Tier 1: Distress & Solvency",
          "name": "Times Interest Earned (TIE)",
          "val": safe_div(ebit, int_exp),
          "fmt": "{:.2f}x",
          "latex": r"\text{TIE} = \frac{\text{EBIT}}{\text{Interest Expense}}",
          "what": "How many times operating profit covers annual debt interest payments.",
          "why": "Coverage below 2.0x signals potential cash flow strain and credit downgrade risk.",
          "where": "Income Statement (Operating Income / EBIT and Interest Expense).",
      },
      {
          "tier": "Tier 1: Distress & Solvency",
          "name": "Current Ratio (CR)",
          "val": safe_div(ca, cl),
          "fmt": "{:.2f}x",
          "latex": r"\text{CR} = \frac{\text{Current Assets}}{\text{Current Liabilities}}",
          "what": "Short-term liquidity cushion to pay obligations due within 12 months.",
          "why": "A sudden drop below 1.0x indicates tightening working capital.",
          "where": "Balance Sheet (Total Current Assets & Total Current Liabilities).",
      },
      {
          "tier": "Tier 1: Distress & Solvency",
          "name": "Quick Ratio (QR)",
          "val": safe_div(quick_num, cl),
          "fmt": "{:.2f}x",
          "latex": r"\text{QR} = \frac{\text{Current Assets} - \text{Inventory}}{\text{Current Liabilities}}",
          "what": "Acid-test liquidity excluding inventory that might be slow to liquidate.",
          "why": "Shows whether the company can survive an immediate demand freeze without selling stock.",
          "where": "Balance Sheet (Current Assets, Inventory & Current Liabilities).",
      },
      {
          "tier": "Tier 2: Core Operating Profitability",
          "name": "RNOA (Return on Net Op. Assets)",
          "val": safe_div(nopat, noa) * 100,
          "fmt": "{:.1f}%",
          "latex": r"\text{RNOA} = \frac{\text{NOPAT}}{\text{Net Operating Assets (NOA)}}",
          "what": "Operating return generated strictly by core business assets (excluding cash & debt).",
          "why": "Strips out capital structure differences so you compare pure operational strength across rivals.",
          "where": "Income Statement (EBIT, Tax) & Balance Sheet (Assets, Cash, Liabilities, Debt).",
      },
      {
          "tier": "Tier 2: Core Operating Profitability",
          "name": "ROIC / ROCE (Capital Return)",
          "val": safe_div(nopat, ic) * 100,
          "fmt": "{:.1f}%",
          "latex": r"\text{ROIC} = \frac{\text{NOPAT}}{\text{Total Debt} + \text{Equity} - \text{Cash}}",
          "what": "Return generated on all debt and equity capital invested in the business.",
          "why": "Measures sustainable economic moat; consistently higher ROIC justifies a valuation premium.",
          "where": "Income Statement (NOPAT) & Balance Sheet (Debt, Equity, Cash).",
      },
      {
          "tier": "Tier 2: Core Operating Profitability",
          "name": "NOPAT (Net Op. Profit After Tax)",
          "val": nopat / 1e6 if pd.notna(nopat) else np.nan,
          "fmt": "${:,.0f}M",
          "latex": r"\text{NOPAT} = \text{EBIT} \times (1 - \text{Effective Tax Rate})",
          "what": "Unlevered operating profit after taxes, ignoring interest income or expense.",
          "why": "Shows raw operational earnings power on an apples-to-apples basis.",
          "where": "Income Statement (EBIT, Tax Provision & Pretax Income).",
      },
      {
          "tier": "Tier 2: Core Operating Profitability",
          "name": "NOPM (Net Op. Profit Margin)",
          "val": safe_div(nopat, rev) * 100,
          "fmt": "{:.1f}%",
          "latex": r"\text{NOPM} = \frac{\text{NOPAT}}{\text{Total Revenue}}",
          "what": "Percentage of revenue converted into unlevered after-tax operating profit.",
          "why": "Highlights pure pricing power and cost control independent of debt load.",
          "where": "Income Statement (NOPAT & Total Revenue).",
      },
      {
          "tier": "Tier 2: Core Operating Profitability",
          "name": "ROE (Return on Equity)",
          "val": safe_div(ni, avg_eq) * 100,
          "fmt": "{:.1f}%",
          "latex": r"\text{ROE} = \frac{\text{Net Income}}{\text{Average Shareholders' Equity}}",
          "what": "Bottom-line profit earned per dollar of shareholders' equity.",
          "why": "Widely tracked by institutional investors, though it can be inflated by high debt.",
          "where": "Income Statement (Net Income) & Balance Sheet (Stockholders' Equity).",
      },
      {
          "tier": "Tier 2: Core Operating Profitability",
          "name": "ROA (Return on Assets)",
          "val": safe_div(ni, avg_ta) * 100,
          "fmt": "{:.1f}%",
          "latex": r"\text{ROA} = \frac{\text{Net Income}}{\text{Average Total Assets}}",
          "what": "Net profit generated per dollar of total balance sheet assets.",
          "why": "Reveals overall asset productivity before leverage amplification.",
          "where": "Income Statement (Net Income) & Balance Sheet (Total Assets).",
      },
      {
          "tier": "Tier 3: Margin & Cash Generation",
          "name": "Gross Profit Margin (GPM)",
          "val": safe_div(gp, rev) * 100,
          "fmt": "{:.1f}%",
          "latex": r"\text{GPM} = \frac{\text{Revenue} - \text{COGS}}{\text{Revenue}}",
          "what": "Direct product markup left after subtracting Cost of Goods Sold.",
          "why": "Diverging GPM between two competitors often signals one is losing pricing power or facing input inflation.",
          "where": "Income Statement (Gross Profit, Total Revenue & Cost of Revenue).",
      },
      {
          "tier": "Tier 3: Margin & Cash Generation",
          "name": "Net Profit Margin (PM)",
          "val": safe_div(ni, rev) * 100,
          "fmt": "{:.1f}%",
          "latex": r"\text{PM} = \frac{\text{Net Income}}{\text{Total Revenue}}",
          "what": "Final bottom-line profit retained from each dollar of sales.",
          "why": "Summarizes total cost discipline across production, overhead, interest, and taxes.",
          "where": "Income Statement (Net Income & Total Revenue).",
      },
      {
          "tier": "Tier 3: Margin & Cash Generation",
          "name": "OCFCL (Op. Cash Flow / Curr. Liab.)",
          "val": safe_div(ocf, avg_cl),
          "fmt": "{:.2f}x",
          "latex": r"\text{OCFCL} = \frac{\text{Operating Cash Flow}}{\text{Average Current Liabilities}}",
          "what": "Real cash generated from operations relative to short-term liabilities.",
          "why": "Detects accounting earnings quality—if profits rise while OCFCL falls, earnings may be aggressive.",
          "where": "Cash Flow Statement (Operating Cash Flow) & Balance Sheet (Current Liabilities).",
      },
      {
          "tier": "Tier 4: Asset Turnover & Efficiency",
          "name": "NOAT (Net Op. Asset Turnover)",
          "val": safe_div(rev, noa),
          "fmt": "{:.2f}x",
          "latex": r"\text{NOAT} = \frac{\text{Total Revenue}}{\text{Net Operating Assets (NOA)}}",
          "what": "Sales generated per dollar of net operating capital deployed.",
          "why": "Pairs with NOPM (RNOA = NOPM × NOAT) to show if returns come from high margins or fast volume.",
          "where": "Income Statement (Total Revenue) & Balance Sheet (NOA).",
      },
      {
          "tier": "Tier 4: Asset Turnover & Efficiency",
          "name": "ART (Accts Receivable Turnover)",
          "val": safe_div(rev, avg_ar),
          "fmt": "{:.2f}x",
          "latex": r"\text{ART} = \frac{\text{Total Revenue}}{\text{Average Accounts Receivable}}",
          "what": "How many times per year the company collects its average customer receivables.",
          "why": "A sharp drop in ART can warn of channel stuffing or customers struggling to pay.",
          "where": "Income Statement (Total Revenue) & Balance Sheet (Accounts Receivable).",
      },
      {
          "tier": "Tier 4: Asset Turnover & Efficiency",
          "name": "INVT (Inventory Turnover)",
          "val": safe_div(cogs, avg_inv),
          "fmt": "{:.2f}x",
          "latex": r"\text{INVT} = \frac{\text{COGS}}{\text{Average Inventory}}",
          "what": "How quickly inventory is sold and replaced over a year.",
          "why": "Slowing turnover ahead of a rival often precedes margin-crushing clearance discounts.",
          "where": "Income Statement (Cost of Revenue) & Balance Sheet (Inventory).",
      },
      {
          "tier": "Tier 4: Asset Turnover & Efficiency",
          "name": "PPET (PP&E Turnover)",
          "val": safe_div(rev, avg_ppe),
          "fmt": "{:.2f}x",
          "latex": r"\text{PPET} = \frac{\text{Total Revenue}}{\text{Average Net PP\&E}}",
          "what": "Revenue produced per dollar of physical property, plant, and equipment.",
          "why": "Measures factory, store, or infrastructure utilization efficiency.",
          "where": "Income Statement (Total Revenue) & Balance Sheet (Net PP&E).",
      },
  ]


def compute_forecasts(inc, bs):
  revs = [
      get_val(inc, ["Total Revenue", "Operating Revenue"], i)
      for i in range(min(3, inc.shape[1]))
  ]
  revs = [r for r in revs if pd.notna(r) and r > 0]
  if not revs:
    return None

  latest_rev = revs[0]
  if len(revs) >= 2:
    n_years = len(revs) - 1
    cagr = (revs[0] / revs[-1]) ** (1.0 / n_years) - 1.0
    growth_rate = float(np.clip(cagr, -0.15, 0.35))
  else:
    growth_rate = 0.05

  fwd_rev = latest_rev * (1.0 + growth_rate)

  opex_ratios = []
  for i in range(min(3, inc.shape[1])):
    r_i = get_val(inc, ["Total Revenue", "Operating Revenue"], i)
    opex_i = get_val(inc, ["Total Expenses", "Operating Expense"], i)
    if pd.isna(opex_i):
      ebit_i = get_val(inc, ["EBIT", "Operating Income"], i)
      if pd.notna(r_i) and pd.notna(ebit_i):
        opex_i = r_i - ebit_i
    if pd.notna(r_i) and pd.notna(opex_i) and r_i > 0:
      opex_ratios.append(opex_i / r_i)

  avg_opex_pct = float(np.mean(opex_ratios)) if opex_ratios else np.nan
  fwd_opex = fwd_rev * avg_opex_pct if pd.notna(avg_opex_pct) else np.nan

  ar_ratios = []
  for i in range(min(3, min(inc.shape[1], bs.shape[1]))):
    r_i = get_val(inc, ["Total Revenue", "Operating Revenue"], i)
    ar_i = get_val(bs, ["Receivables", "Accounts Receivable"], i)
    if pd.notna(r_i) and pd.notna(ar_i) and r_i > 0:
      ar_ratios.append(ar_i / r_i)

  avg_ar_pct = float(np.mean(ar_ratios)) if ar_ratios else np.nan
  fwd_ar = fwd_rev * avg_ar_pct if pd.notna(avg_ar_pct) else np.nan

  return {
      "fwd_rev": fwd_rev / 1e6,
      "growth_pct": growth_rate * 100,
      "fwd_opex": fwd_opex / 1e6 if pd.notna(fwd_opex) else np.nan,
      "opex_pct": avg_opex_pct * 100 if pd.notna(avg_opex_pct) else np.nan,
      "fwd_ar": fwd_ar / 1e6 if pd.notna(fwd_ar) else np.nan,
      "dso_days": avg_ar_pct * 365 if pd.notna(avg_ar_pct) else np.nan,
  }


def analyze_ticker_news(ticker):
  pos_words = [
      "beat", "beats", "surge", "surges", "jump", "rally", "record",
      "growth", "upgrade", "strong", "profit", "gain", "bull",
      "outperform", "dividend", "soar", "rise", "boost", "buy", "top",
  ]
  neg_words = [
      "miss", "misses", "drop", "drops", "fall", "plunge", "lawsuit",
      "fine", "downgrade", "weak", "loss", "cut", "bear", "slump",
      "warn", "probe", "recall", "decline", "risk", "crash", "sell",
  ]
  parsed = []
  raw_scores = []
  try:
    news_items = yf.Ticker(ticker).news[:8]
    for item in news_items:
      content = item.get("content", {})
      title = content.get("title") or item.get("title", "Headline")
      link = content.get("canonicalUrl", {}).get("url") or item.get("link", "#")
      t_low = title.lower()
      s = sum(1 for w in pos_words if w in t_low) - sum(
          1 for w in neg_words if w in t_low
      )
      s_clamped = max(-2, min(2, s))
      raw_scores.append(s_clamped)
      if s_clamped > 0:
        tag = "🟢 Positive"
      elif s_clamped < 0:
        tag = "🔴 Negative"
      else:
        tag = "⚪ Neutral"
      parsed.append((tag, title, link))
  except Exception:
    pass

  if raw_scores:
    avg_s = float(np.mean(raw_scores))
    bullish_pct = float(np.clip(((avg_s + 2.0) / 4.0) * 100.0, 0.0, 100.0))
  else:
    bullish_pct = 50.0

  return parsed, bullish_pct


# --- 2. EXECUTION ENGINE ---
if run_btn:
  if not ticker_a or not ticker_b or ticker_a == ticker_b:
    st.error("Please enter two different valid stock tickers.")
    st.stop()

  with st.spinner(
      f"Fetching prices, statements, peers & news for {ticker_a} &"
      f" {ticker_b}..."
  ):
    data, usd_to_sgd = get_pair_data(ticker_a, ticker_b, lookback)
    inc_a, bs_a, cf_a, info_a = get_financials(ticker_a)
    inc_b, bs_b, cf_b, info_b = get_financials(ticker_b)
    news_a, sent_score_a = analyze_ticker_news(ticker_a)
    news_b, sent_score_b = analyze_ticker_news(ticker_b)

  if len(data) < 60:
    st.error(
        "Not enough overlapping price data found. Check your ticker symbols"
        " (e.g., add '.SI' for SGX stocks)."
    )
    st.stop()

  # Cointegration, Hedge Ratio, Z-Score & Half-Life
  coint_score, p_value, _ = coint(data["A"], data["B"])
  X = sm.add_constant(data["B"])
  model = sm.OLS(data["A"], X).fit()
  hedge_ratio = float(model.params["B"])

  spread = data["A"] - hedge_ratio * data["B"]
  half_life_days = calculate_half_life(spread)
  z_score = (spread - spread.rolling(30).mean()) / spread.rolling(30).std()
  latest_z = float(z_score.iloc[-1])
  price_a = float(data["A"].iloc[-1])
  price_b = float(data["B"].iloc[-1])

  # --- 3. PLAIN-ENGLISH TRADE BLUEPRINT ---
  st.subheader(
      "2. Trade Blueprint (Sizing & Hold Time)",
      anchor="2-trade-blueprint-sizing-hold-time",
  )

  is_sgx = ticker_a.endswith(".SI") and ticker_b.endswith(".SI")
  currency_sym = "S$" if is_sgx else "US$"
  deployable_cap = capital_sgd if is_sgx else (capital_sgd / usd_to_sgd)

  weight_a = 1.0 / (1.0 + abs(hedge_ratio))
  weight_b = abs(hedge_ratio) / (1.0 + abs(hedge_ratio))
  alloc_a = deployable_cap * weight_a
  alloc_b = deployable_cap * weight_b
  alloc_a_sgd = capital_sgd * weight_a
  alloc_b_sgd = capital_sgd * weight_b
  shares_a = alloc_a / price_a
  shares_b = alloc_b / price_b

  if pd.notna(half_life_days) and 1 <= half_life_days <= 180:
    hl_rounded = int(round(half_life_days))
    hold_text = f"~{hl_rounded} to {hl_rounded * 2} trading days"
    hl_metric = f"~{hl_rounded} days"
  else:
    hold_text = "Unpredictable (spread is drifting, not mean-reverting)"
    hl_metric = "N/A (Drifting)"

  with st.container(border=True):
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Cointegration p-value",
        f"{p_value:.4f}",
        delta="Valid (<0.05)" if p_value < 0.05 else "Weak (>=0.05)",
        delta_color="normal" if p_value < 0.05 else "inverse",
    )
    m2.metric("Current Z-Score", f"{latest_z:.2f} σ")
    m3.metric(
        "Typical Half-Life",
        hl_metric,
        help="Average trading days for the price gap to close halfway back to normal.",
    )
    m4.metric(
        "Total Budget",
        f"S${capital_sgd:.0f} ({currency_sym}{deployable_cap:.2f})",
        help=f"1 USD ≈ {usd_to_sgd:.2f} SGD",
    )

    st.divider()

    if p_value >= 0.05:
      st.warning(
          f"⚠️ **Statistical Warning (p = {p_value:.3f}):** These two stocks are"
          " NOT reliably cointegrated right now. Only use the sizing below for"
          " paper-trading practice."
      )

    if latest_z >= 2.0:
      st.error(
          f"🚨 **ACTIVE TRADE SIGNAL NOW (Z = +{latest_z:.2f}σ):** {ticker_a}"
          f" is overpriced relative to {ticker_b}."
      )
      short_tick, long_tick = ticker_a, ticker_b
      short_usd, long_usd = alloc_a, alloc_b
      short_sgd, long_sgd = alloc_a_sgd, alloc_b_sgd
      short_sh, long_sh = shares_a, shares_b
      short_px, long_px = price_a, price_b
    elif latest_z <= -2.0:
      st.success(
          f"🚨 **ACTIVE TRADE SIGNAL NOW (Z = {latest_z:.2f}σ):** {ticker_a}"
          f" is underpriced relative to {ticker_b}."
      )
      long_tick, short_tick = ticker_a, ticker_b
      long_usd, short_usd = alloc_a, alloc_b
      long_sgd, short_sgd = alloc_a_sgd, alloc_b_sgd
      long_sh, short_sh = shares_a, shares_b
      long_px, short_px = price_a, price_b
    else:
      st.info(
          f"⏳ **WAIT MODE (Current Z = {latest_z:.2f}σ — Not at ±2.0σ yet):**"
          " Below is your exact game plan if you enter on the current lean"
          " (or once Z crosses ±2.0σ):"
      )
      if latest_z >= 0:
        short_tick, long_tick = ticker_a, ticker_b
        short_usd, long_usd = alloc_a, alloc_b
        short_sgd, long_sgd = alloc_a_sgd, alloc_b_sgd
        short_sh, long_sh = shares_a, shares_b
        short_px, long_px = price_a, price_b
      else:
        long_tick, short_tick = ticker_a, ticker_b
        long_usd, short_usd = alloc_a, alloc_b
        long_sgd, short_sgd = alloc_a_sgd, alloc_b_sgd
        long_sh, short_sh = shares_a, shares_b
        long_px, short_px = price_a, price_b

    b1, b2, b3 = st.columns(3)
    with b1:
      st.success(
          f"### 1️⃣ BUY (Long) {long_tick}\n"
          f"* **Amount:** **S${long_sgd:.2f}** ({currency_sym}{long_usd:.2f})\n"
          f"* **Quantity:** ~**{long_sh:.3f} shares** @ {currency_sym}{long_px:.2f}\n"
          f"* **Why:** This is the undervalued leg expected to bounce up."
      )
    with b2:
      st.error(
          f"### 2️⃣ SHORT (Sell) {short_tick}\n"
          f"* **Amount:** **S${short_sgd:.2f}** ({currency_sym}{short_usd:.2f})\n"
          f"* **Quantity:** ~**{short_sh:.3f} shares** @ {currency_sym}{short_px:.2f}\n"
          f"* **Why:** This is the overvalued leg expected to pull back."
      )
    with b3:
      st.warning(
          f"### 3️⃣ HOLD & EXIT RULES\n"
          f"* **Expected Hold:** **{hold_text}**\n"
          f"* **Take Profit:** Close both legs when Z-Score returns to **0.0σ**\n"
          f"* **Stop Loss:** Close both legs if Z-Score blows out past **±3.5σ**"
      )

  # --- 4. SEPARATE TIERED FUNDAMENTAL SCHEDULES WITH LATEX POPOVERS ---
  st.subheader(
      "3. Fundamental Health Schedules (By Priority Tier)",
      anchor="3-fundamental-health-schedules-by-priority-tier",
  )
  st.caption(
      "Click the **'📐 Formulas & What/Why Guide'** button inside each tier to"
      " view rendered LaTeX equations, meanings, and statement sources."
  )

  ratios_a = compute_tiered_ratios(inc_a, bs_a, cf_a, info_a)
  ratios_b = compute_tiered_ratios(inc_b, bs_b, cf_b, info_b)

  peer_medians = [np.nan] * len(ratios_a)
  sector_label = "Industry Median"
  if include_industry:
    peers, sector_name = get_sector_peers(info_a, ticker_a, ticker_b)
    sector_label = f"Sector Median ({', '.join(peers)})"
    all_peer_vals = [[] for _ in range(len(ratios_a))]
    for p_tick in peers:
      if p_tick == ticker_a:
        p_rats = ratios_a
      elif p_tick == ticker_b:
        p_rats = ratios_b
      else:
        p_inc, p_bs, p_cf, p_info = get_financials(p_tick)
        p_rats = compute_tiered_ratios(p_inc, p_bs, p_cf, p_info)
      for idx, item in enumerate(p_rats):
        if pd.notna(item["val"]):
          all_peer_vals[idx].append(item["val"])
    peer_medians = [
        float(np.median(vals)) if vals else np.nan for vals in all_peer_vals
    ]

  tiers_ordered = [
      (
          "Tier 1: Distress & Solvency",
          "🚨 Tier 1: Distress & Solvency (Most Critical — Bankruptcy & Debt Check)",
      ),
      (
          "Tier 2: Core Operating Profitability",
          "⚙️ Tier 2: Core Operating Profitability (Unlevered & Equity Returns)",
      ),
      (
          "Tier 3: Margin & Cash Generation",
          "💵 Tier 3: Margin & Cash Generation (Pricing Power & Cash Backing)",
      ),
      (
          "Tier 4: Asset Turnover & Efficiency",
          "🔄 Tier 4: Asset Turnover & Efficiency (Working Capital & Asset Speed)",
      ),
  ]

  for tier_key, tier_heading in tiers_ordered:
    with st.container(border=True):
      h_col, pop_col = st.columns([3, 1.3])
      h_col.markdown(f"#### {tier_heading}")

      tier_indices = [
          i for i, r in enumerate(ratios_a) if r["tier"] == tier_key
      ]

      with pop_col.popover(
          "📐 Formulas & What/Why Guide", use_container_width=True
      ):
        st.markdown(f"### {tier_key}")
        for idx in tier_indices:
          item = ratios_a[idx]
          st.markdown(f"**{item['name']}**")
          st.latex(item["latex"])
          st.markdown(
              f"- **What:** {item['what']}\n"
              f"- **Why:** {item['why']}\n"
              f"- **Where to find:** {item['where']}"
          )
          st.divider()

      tier_rows = []
      for idx in tier_indices:
        ra = ratios_a[idx]
        rb = ratios_b[idx]
        fmt = ra["fmt"]
        row = {
            "Metric": ra["name"],
            ticker_a: fmt.format(ra["val"]) if pd.notna(ra["val"]) else "N/A",
            ticker_b: fmt.format(rb["val"]) if pd.notna(rb["val"]) else "N/A",
            "Quick Summary": ra["what"],
        }
        if include_industry:
          med = peer_medians[idx]
          row["Industry Median"] = fmt.format(med) if pd.notna(med) else "N/A"
        tier_rows.append(row)

      cols_order = ["Metric", ticker_a, ticker_b]
      if include_industry:
        cols_order.append("Industry Median")
      cols_order.append("Quick Summary")

      st.dataframe(
          pd.DataFrame(tier_rows)[cols_order],
          use_container_width=True,
          hide_index=True,
      )

  # --- 5. 1-YEAR FORWARD PROJECTIONS ---
  st.subheader(
      "4. 1-Year Forward Financial Projections",
      anchor="4-1-year-forward-financial-projections",
  )
  fc_a = compute_forecasts(inc_a, bs_a)
  fc_b = compute_forecasts(inc_b, bs_b)

  if fc_a and fc_b:
    with st.container(border=True):
      f_head, f_pop = st.columns([3, 1.3])
      f_head.markdown("#### 🔮 Next Fiscal Year Driver-Based Estimates (Millions)")
      with f_pop.popover("📐 Forecast Formulas & Logic", use_container_width=True):
        st.markdown("**Forecasted Revenue**")
        st.latex(r"\text{Rev}_{t+1} = \text{Rev}_t \times (1 + \text{CAGR}_{\text{hist}})")
        st.markdown("**Forecasted Operating Expenses**")
        st.latex(r"\text{OpEx}_{t+1} = \text{Rev}_{t+1} \times \overline{\left(\frac{\text{OpEx}}{\text{Rev}}\right)}")
        st.markdown("**Forecasted Accounts Receivable**")
        st.latex(r"\text{AR}_{t+1} = \text{Rev}_{t+1} \times \overline{\left(\frac{\text{AR}}{\text{Rev}}\right)}")

      fc_rows = [
          {
              "Projected Line Item": "Forecasted Revenue",
              ticker_a: f"${fc_a['fwd_rev']:,.1f}M ({fc_a['growth_pct']:+.1f}%)",
              ticker_b: f"${fc_b['fwd_rev']:,.1f}M ({fc_b['growth_pct']:+.1f}%)",
          },
          {
              "Projected Line Item": "Forecasted Operating Expenses",
              ticker_a: (
                  f"${fc_a['fwd_opex']:,.1f}M ({fc_a['opex_pct']:.1f}% of Rev)"
                  if pd.notna(fc_a["fwd_opex"])
                  else "N/A"
              ),
              ticker_b: (
                  f"${fc_b['fwd_opex']:,.1f}M ({fc_b['opex_pct']:.1f}% of Rev)"
                  if pd.notna(fc_b["fwd_opex"])
                  else "N/A"
              ),
          },
          {
              "Projected Line Item": "Forecasted Accounts Receivable",
              ticker_a: (
                  f"${fc_a['fwd_ar']:,.1f}M (~{fc_a['dso_days']:.0f} DSO days)"
                  if pd.notna(fc_a["fwd_ar"])
                  else "N/A"
              ),
              ticker_b: (
                  f"${fc_b['fwd_ar']:,.1f}M (~{fc_b['dso_days']:.0f} DSO days)"
                  if pd.notna(fc_b["fwd_ar"])
                  else "N/A"
              ),
          },
      ]
      st.dataframe(pd.DataFrame(fc_rows), use_container_width=True, hide_index=True)
  else:
    st.info("Insufficient multi-year statement history to generate projections.")

  # --- 6. EXPANDABLE HISTORICAL FINANCIAL STATEMENTS ---
  st.subheader(
      "5. Historical Financial Statements Explorer",
      anchor="5-historical-financial-statements-explorer",
  )
  with st.expander(
      f"📂 Open Raw Balance Sheets, Income Statements & Cash Flows ({ticker_a}"
      f" vs {ticker_b})",
      expanded=False,
  ):
    stmt_choice = st.radio(
        "Select Statement Type:",
        ["Balance Sheet", "Income Statement", "Cash Flow Statement"],
        horizontal=True,
    )

    tab_a, tab_b = st.tabs([f"{ticker_a} Statements", f"{ticker_b} Statements"])

    def format_stmt(df):
      if df is None or df.empty:
        return pd.DataFrame(
            {"Message": ["No historical statement data available."]}
        )
      df_clean = df.copy()
      df_clean.columns = [
          col.strftime("%Y-%m-%d") if hasattr(col, "strftime") else str(col)
          for col in df_clean.columns
      ]
      return df_clean.map(
          lambda x: (
              f"{x / 1e6:,.1f}M"
              if isinstance(x, (int, float)) and pd.notna(x)
              else x
          )
      )

    with tab_a:
      st.caption(f"All figures in Millions ({ticker_a} reporting currency)")
      if stmt_choice == "Balance Sheet":
        st.dataframe(format_stmt(bs_a), use_container_width=True)
      elif stmt_choice == "Income Statement":
        st.dataframe(format_stmt(inc_a), use_container_width=True)
      else:
        st.dataframe(format_stmt(cf_a), use_container_width=True)

    with tab_b:
      st.caption(f"All figures in Millions ({ticker_b} reporting currency)")
      if stmt_choice == "Balance Sheet":
        st.dataframe(format_stmt(bs_b), use_container_width=True)
      elif stmt_choice == "Income Statement":
        st.dataframe(format_stmt(inc_b), use_container_width=True)
      else:
        st.dataframe(format_stmt(cf_b), use_container_width=True)

  # --- 7. ROLLING Z-SCORE CHART ---
  st.subheader(
      "6. Rolling 30-Day Spread Z-Score",
      anchor="6-rolling-30-day-spread-z-score",
  )
  fig = go.Figure()
  fig.add_trace(
      go.Scatter(
          x=z_score.index,
          y=z_score,
          mode="lines",
          name="Z-Score",
          line=dict(color="#4285F4", width=2),
      )
  )
  fig.add_hline(y=2.0, line_dash="dash", line_color="#DB4437", annotation_text="+2.0σ")
  fig.add_hline(y=-2.0, line_dash="dash", line_color="#0F9D58", annotation_text="-2.0σ")
  fig.add_hline(y=0.0, line_dash="dot", line_color="gray")
  fig.update_layout(
      height=320,
      margin=dict(l=20, r=20, t=20, b=20),
      yaxis_title="Standard Deviations (σ)",
  )
  st.plotly_chart(fig, use_container_width=True)

  # --- 8. OVERALL MARKET SENTIMENT SCORE & HEADLINES ---
  st.subheader(
      "7. Overall Market Sentiment & News Breakdown",
      anchor="7-overall-market-sentiment-news-breakdown",
  )

  with st.container(border=True):
    s1, s2, s3 = st.columns(3)
    diff_sent = sent_score_a - sent_score_b

    def label_mood(pct):
      if pct >= 60:
        return "Bullish"
      elif pct <= 40:
        return "Bearish"
      return "Neutral"

    s1.metric(
        f"{ticker_a} Market Sentiment",
        f"{sent_score_a:.0f}% ({label_mood(sent_score_a)})",
        delta=f"{sent_score_a - 50:+.0f}% vs Neutral",
    )
    s2.metric(
        f"{ticker_b} Market Sentiment",
        f"{sent_score_b:.0f}% ({label_mood(sent_score_b)})",
        delta=f"{sent_score_b - 50:+.0f}% vs Neutral",
    )

    if abs(diff_sent) < 5:
      favored = "Balanced / Tied"
      fav_delta = "No strong news bias"
    elif diff_sent > 0:
      favored = f"{ticker_a} Favored"
      fav_delta = f"+{diff_sent:.0f}% more bullish than {ticker_b}"
    else:
      favored = f"{ticker_b} Favored"
      fav_delta = f"+{abs(diff_sent):.0f}% more bullish than {ticker_a}"

    s3.metric("Relative Sentiment Edge", favored, delta=fav_delta)

  n1, n2 = st.columns(2)
  for col, ticker, news_list in [
      (n1, ticker_a, news_a),
      (n2, ticker_b, news_b),
  ]:
    with col:
      st.markdown(f"**Recent Headlines for {ticker}**")
      if not news_list:
        st.write("No recent headlines found.")
      for tag, title, link in news_list:
        st.markdown(f"- **{tag}** — [{title}]({link})")
