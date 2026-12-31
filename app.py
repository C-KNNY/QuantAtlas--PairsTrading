import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint
import streamlit as st
import yfinance as yf

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Pairs Arbitrage & Fundamental Screener", layout="wide"
)
st.title("📊 Pairs Arbitrage & Fundamental Screener")

st.markdown(
    "**Jump to:** "
    "[1. Pair & Capital](#1-select-pair-capital) • "
    "[2. Trade Blueprint](#2-trade-blueprint-sizing-hold-time) • "
    "[3. Tiered Fundamental Ratios](#3-fundamental-health-schedules-by-priority-tier) • "
    "[4. Forward Projections](#4-1-year-forward-financial-projections) • "
    "[5. Historical Statements](#5-historical-financial-statements-explorer) • "
    "[6. Z-Score Chart](#6-rolling-30-day-spread-z-score) • "
    "[7. Valuation & Targets](#7-valuation-implied-expectations-targets) • "
    "[8. Market Sentiment](#8-overall-market-sentiment-news-breakdown)"
)

# --- PRESET CATALOG ---
PRESET_MAP = {
    # US Consumer & Retail
    "US Beverages: KO vs PEP": ("KO", "PEP"),
    "US Home Improvement: HD vs LOW": ("HD", "LOW"),
    "US Big-Box Retail: WMT vs TGT": ("WMT", "TGT"),
    "US Quick-Service Food: MCD vs YUM": ("MCD", "YUM"),
    # US Financials & Payments
    "US Payments: V vs MA": ("V", "MA"),
    "US Investment Banks: JPM vs BAC": ("JPM", "BAC"),
    # US Tech & Semis
    "US Chips (AI/GPU): NVDA vs AMD": ("NVDA", "AMD"),
    "US Enterprise Software: MSFT vs ORCL": ("MSFT", "ORCL"),
    "US Foundries/Semi Equip: LRCX vs KLAC": ("LRCX", "KLAC"),
    # US Industrials, Freight & Energy
    "US Rail Freight: UNP vs CSX": ("UNP", "CSX"),
    "US Parcel Logistics: UPS vs FDX": ("UPS", "FDX"),
    "US Energy Majors: XOM vs CVX": ("XOM", "CVX"),
    # US Healthcare & Telecom
    "US Pharma: JNJ vs PFE": ("JNJ", "PFE"),
    "US Telecom: T vs VZ": ("T", "VZ"),
    # Singapore (SGX)
    "SG Banks: D05.SI (DBS) vs O39.SI (OCBC)": ("D05.SI", "O39.SI"),
    "SG Banks: D05.SI (DBS) vs U11.SI (UOB)": ("D05.SI", "U11.SI"),
    "SG Industrial REITs: A17U.SI (CLAR) vs M44U.SI (MLT)": ("A17U.SI", "M44U.SI"),
    "SG Retail/Comm REITs: C38U.SI (CICT) vs N2IU.SI (MPACT)": ("C38U.SI", "N2IU.SI"),
    "SG Telcos/Transport: Z74.SI (Singtel) vs C6L.SI (SIA)": ("Z74.SI", "C6L.SI"),
}

qp = st.query_params
qp_pair = qp.get("pair", "")
if isinstance(qp_pair, str) and "-" in qp_pair:
  qp_a, qp_b = [x.strip().upper() for x in qp_pair.split("-", 1)]
else:
  qp_a, qp_b = ("KO", "PEP")

# --- 1. PAIR & CAPITAL INPUT BOX ---
with st.container(border=True):
  st.subheader("1. Select Pair & Capital", anchor="1-select-pair-capital")

  preset = st.selectbox(
      "Quick Presets (or choose 'Custom' below):",
      ["Custom"] + list(PRESET_MAP.keys()),
  )
  default_a, default_b = PRESET_MAP.get(preset, (qp_a or "KO", qp_b or "PEP"))

  col1, col2, col3, col4, col5 = st.columns([1.1, 1.1, 0.9, 0.9, 0.9])
  ticker_a = col1.text_input("Stock A Ticker", value=default_a).strip().upper()
  ticker_b = col2.text_input("Stock B Ticker", value=default_b).strip().upper()
  capital_sgd = col3.number_input("Capital (S$)", min_value=50.0, value=300.0, step=50.0)
  fee_per_order = col4.number_input(
      "Fee / Order ($)",
      min_value=0.0,
      value=1.00,
      step=0.25,
      help="Commission per single buy/sell order in the stock's trading currency.",
  )
  lookback = col5.selectbox("Lookback Period", ["1y", "2y", "5y"], index=0)

  c_opt1, c_opt2 = st.columns([2, 1])
  include_industry = c_opt1.checkbox(
      "Include Industry Peer Median Benchmark (adds ~5–10s to fetch sector peers)",
      value=True,
  )
  allow_fractional = c_opt2.checkbox(
      "Allow fractional shares",
      value=True,
      help="Uncheck to inspect whole-share rounding impact on small SGD budgets.",
  )

  run_btn = st.button(
      "🚀 Run Full Quantamental Analysis",
      type="primary",
      use_container_width=True,
  )

# --- SESSION STATE ---
st.session_state.setdefault("last_run", None)
st.session_state.setdefault("use_custom_rt_fee", False)
st.session_state.setdefault("show_fee_breakdown", False)
st.session_state.setdefault("calc_comm_per_order", float(fee_per_order))
st.session_state.setdefault("calc_platform_per_order", 0.0)
st.session_state.setdefault("calc_pct_bps", 0.0)
st.session_state.setdefault("calc_fx_fee", 0.0)
st.session_state.setdefault("calc_short_apr_pct", 0.0)
st.session_state.setdefault("calc_hold_days", 15)
st.session_state.setdefault("calc_rt_fee_override", float(fee_per_order * 4.0))
st.session_state.setdefault("calc_borrow_override", 0.0)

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
  try:
    info = t.info or {}
  except Exception:
    info = {}
  return t.income_stmt, t.balance_sheet, t.cashflow, info


@st.cache_data(ttl=3600)
def get_next_earnings_str(ticker):
  try:
    cal = yf.Ticker(ticker).calendar
    if isinstance(cal, dict) and "Earnings Date" in cal and cal["Earnings Date"]:
      return str(cal["Earnings Date"][0])[:10]
    if hasattr(cal, "empty") and not cal.empty and "Earnings Date" in cal.index:
      return str(cal.loc["Earnings Date"].iloc[0])[:10]
  except Exception:
    pass
  return "N/A"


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
        "Consumer Defensive": ["KO", "PEP", "WMT", "TGT", "PG"],
        "Financial Services": ["V", "MA", "JPM", "BAC", "AXP"],
        "Technology": ["NVDA", "AMD", "INTC", "AVGO", "MSFT"],
        "Consumer Cyclical": ["HD", "LOW", "MCD", "YUM", "AMZN"],
        "Healthcare": ["JNJ", "PFE", "UNH", "ABBV", "MRK"],
        "Communication Services": ["T", "VZ", "GOOGL", "META", "TMUS"],
        "Energy": ["XOM", "CVX", "COP", "SLB", "EOG"],
        "Industrials": ["UNP", "CSX", "UPS", "FDX", "CAT"],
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


def get_statement_meta(inc, info):
  ccy = (info or {}).get("financialCurrency") or (info or {}).get("currency") or "N/A"
  period_str = "N/A"
  if inc is not None and not inc.empty:
    col = inc.columns[0]
    period_str = col.strftime("%Y-%m-%d") if hasattr(col, "strftime") else str(col)
  return ccy, period_str


def is_fin_or_reit(ticker, info):
  sector = (info or {}).get("sector", "")
  sgx_fin_reit = (
      "D05.SI", "O39.SI", "U11.SI",
      "A17U.SI", "M44U.SI", "C38U.SI", "N2IU.SI",
  )
  return any(s in sector for s in ("Financial", "Real Estate")) or ticker in sgx_fin_reit


def compute_tiered_ratios(inc, bs, cf, info):
  rev = get_val(inc, ["Total Revenue", "Operating Revenue"], 0)
  cogs = get_val(inc, ["Cost Of Revenue", "Reconciled Cost Of Revenue"], 0)
  gp = get_val(inc, ["Gross Profit"], 0)
  if pd.isna(gp) and pd.notna(rev) and pd.notna(cogs):
    gp = rev - cogs
  ebit = get_val(inc, ["EBIT", "Operating Income"], 0)
  int_exp = abs(get_val(inc, ["Interest Expense", "Interest Expense Non Operating"], 0))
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
  cash = get_val(bs, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"], 0)
  ar = get_val(bs, ["Receivables", "Accounts Receivable"], 0)
  ar_prev = get_val(bs, ["Receivables", "Accounts Receivable"], 1)
  inv = get_val(bs, ["Inventory"], 0)
  inv_prev = get_val(bs, ["Inventory"], 1)
  ppe = get_val(bs, ["Net PPE", "Properties"], 0)
  ppe_prev = get_val(bs, ["Net PPE", "Properties"], 1)
  ta = get_val(bs, ["Total Assets"], 0)
  ta_prev = get_val(bs, ["Total Assets"], 1)
  tl = get_val(bs, ["Total Liabilities Net Minority Interest", "Total Liabilities"], 0)
  td = get_val(bs, ["Total Debt"], 0)
  eq = get_val(bs, ["Stockholders Equity", "Common Stock Equity", "Total Equity"], 0)
  eq_prev = get_val(bs, ["Stockholders Equity", "Common Stock Equity", "Total Equity"], 1)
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
  ocf = get_val(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"], 0)
  mkt_cap = (info or {}).get("marketCap", np.nan)
  wc = (ca - cl) if (pd.notna(ca) and pd.notna(cl)) else np.nan

  if all(pd.notna(x) for x in [wc, re, ebit, mkt_cap, rev, ta, tl]) and ta > 0 and tl > 0:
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
      {"tier": "Tier 1: Distress & Solvency", "name": "Altman Z-Score", "val": z_altman, "fmt": "{:.2f}", "dir": "high",
       "latex": r"Z = 1.2\frac{WC}{TA} + 1.4\frac{RE}{TA} + 3.3\frac{EBIT}{TA} + 0.6\frac{MVE}{TL} + 1.0\frac{Sales}{TA}",
       "what": "Bankruptcy score (<1.8 distress, >3.0 safe; guarded for banks/REITs).", "why": "Avoid insolvency traps in the long leg."},
      {"tier": "Tier 1: Distress & Solvency", "name": "Debt-to-Equity (D/E)", "val": safe_div(td, eq), "fmt": "{:.2f}x", "dir": "peer_low",
       "latex": r"\text{D/E} = \frac{\text{Total Debt}}{\text{Shareholders' Equity}}",
       "what": "Leverage relative to equity.", "why": "High debt amplifies rate-shock drawdowns."},
      {"tier": "Tier 1: Distress & Solvency", "name": "Times Interest Earned (TIE)", "val": safe_div(ebit, int_exp), "fmt": "{:.2f}x", "dir": "high",
       "latex": r"\text{TIE} = \frac{\text{EBIT}}{\text{Interest Expense}}",
       "what": "Operating profit coverage of interest.", "why": "Below 1.5x–2.0x flags refinancing stress."},
      {"tier": "Tier 1: Distress & Solvency", "name": "Current Ratio (CR)", "val": safe_div(ca, cl), "fmt": "{:.2f}x", "dir": "high",
       "latex": r"\text{CR} = \frac{\text{Current Assets}}{\text{Current Liabilities}}",
       "what": "Short-term liquidity cushion.", "why": "Guards against working-capital squeezes."},
      {"tier": "Tier 1: Distress & Solvency", "name": "Quick Ratio (QR)", "val": safe_div(quick_num, cl), "fmt": "{:.2f}x", "dir": "high",
       "latex": r"\text{QR} = \frac{\text{Current Assets} - \text{Inventory}}{\text{Current Liabilities}}",
       "what": "Liquidity excluding inventory.", "why": "Tests near-term cash resilience."},
      {"tier": "Tier 2: Core Operating Profitability", "name": "RNOA (Return on Net Op. Assets)", "val": safe_div(nopat, noa) * 100, "fmt": "{:.1f}%", "dir": "peer_high",
       "latex": r"\text{RNOA} = \frac{\text{NOPAT}}{\text{NOA}}",
       "what": "Core operating asset return.", "why": "Strips financing mix across rivals."},
      {"tier": "Tier 2: Core Operating Profitability", "name": "ROIC / ROCE (Capital Return)", "val": safe_div(nopat, ic) * 100, "fmt": "{:.1f}%", "dir": "peer_high",
       "latex": r"\text{ROIC} = \frac{\text{NOPAT}}{\text{Debt} + \text{Equity} - \text{Cash}}",
       "what": "Return on invested capital.", "why": "Proxies moat durability."},
      {"tier": "Tier 2: Core Operating Profitability", "name": "NOPAT (Net Op. Profit After Tax)", "val": nopat / 1e6 if pd.notna(nopat) else np.nan, "fmt": "{:,.0f}M", "dir": "peer_high",
       "latex": r"\text{NOPAT} = \text{EBIT}(1 - t)",
       "what": "Unlevered after-tax operating profit.", "why": "Apples-to-apples operating scale."},
      {"tier": "Tier 2: Core Operating Profitability", "name": "NOPM (Net Op. Profit Margin)", "val": safe_div(nopat, rev) * 100, "fmt": "{:.1f}%", "dir": "peer_high",
       "latex": r"\text{NOPM} = \frac{\text{NOPAT}}{\text{Revenue}}",
       "what": "Operating profit per revenue unit.", "why": "Captures pricing power and overhead."},
      {"tier": "Tier 2: Core Operating Profitability", "name": "ROE (Return on Equity)", "val": safe_div(ni, avg_eq) * 100, "fmt": "{:.1f}%", "dir": "peer_high",
       "latex": r"\text{ROE} = \frac{\text{Net Income}}{\text{Avg Equity}}",
       "what": "Equity return (can be debt-boosted).", "why": "Key benchmark for banks & equity holders."},
      {"tier": "Tier 2: Core Operating Profitability", "name": "ROA (Return on Assets)", "val": safe_div(ni, avg_ta) * 100, "fmt": "{:.1f}%", "dir": "peer_high",
       "latex": r"\text{ROA} = \frac{\text{Net Income}}{\text{Avg Assets}}",
       "what": "Net profit per unit of assets.", "why": "Checks overall asset productivity."},
      {"tier": "Tier 3: Margin & Cash Generation", "name": "Gross Profit Margin (GPM)", "val": safe_div(gp, rev) * 100, "fmt": "{:.1f}%", "dir": "peer_high",
       "latex": r"\text{GPM} = \frac{\text{Revenue} - \text{COGS}}{\text{Revenue}}",
       "what": "Direct product markup.", "why": "Divergence signals input/pricing shifts."},
      {"tier": "Tier 3: Margin & Cash Generation", "name": "Net Profit Margin (PM)", "val": safe_div(ni, rev) * 100, "fmt": "{:.1f}%", "dir": "peer_high",
       "latex": r"\text{PM} = \frac{\text{Net Income}}{\text{Revenue}}",
       "what": "Bottom-line margin.", "why": "Summarizes full cost discipline."},
      {"tier": "Tier 3: Margin & Cash Generation", "name": "OCFCL (Op. Cash Flow / Curr. Liab.)", "val": safe_div(ocf, avg_cl), "fmt": "{:.2f}x", "dir": "high",
       "latex": r"\text{OCFCL} = \frac{\text{OCF}}{\text{Avg Curr. Liab.}}",
       "what": "Operating cash vs short-term debt.", "why": "Tests earnings cash backing."},
      {"tier": "Tier 4: Asset Turnover & Efficiency", "name": "NOAT (Net Op. Asset Turnover)", "val": safe_div(rev, noa), "fmt": "{:.2f}x", "dir": "peer_high",
       "latex": r"\text{NOAT} = \frac{\text{Revenue}}{\text{NOA}}",
       "what": "Sales per net operating asset.", "why": "Pairs with NOPM to drive RNOA."},
      {"tier": "Tier 4: Asset Turnover & Efficiency", "name": "ART (Accts Receivable Turnover)", "val": safe_div(rev, avg_ar), "fmt": "{:.2f}x", "dir": "peer_high",
       "latex": r"\text{ART} = \frac{\text{Revenue}}{\text{Avg AR}}",
       "what": "Receivable collection pace.", "why": "Drops can warn of billing/credit strain."},
      {"tier": "Tier 4: Asset Turnover & Efficiency", "name": "INVT (Inventory Turnover)", "val": safe_div(cogs, avg_inv), "fmt": "{:.2f}x", "dir": "peer_high",
       "latex": r"\text{INVT} = \frac{\text{COGS}}{\text{Avg Inventory}}",
       "what": "Inventory sell-through speed.", "why": "Slowdowns can precede markdowns."},
      {"tier": "Tier 4: Asset Turnover & Efficiency", "name": "PPET (PP&E Turnover)", "val": safe_div(rev, avg_ppe), "fmt": "{:.2f}x", "dir": "peer_high",
       "latex": r"\text{PPET} = \frac{\text{Revenue}}{\text{Avg Net PP\&E}}",
       "what": "Revenue per physical asset.", "why": "Tracks capex utilization."},
  ]


def classify_cell(metric_name, val, direction, peer_med, is_fin_reit):
  if pd.isna(val):
    return "grey"
  if metric_name == "Altman Z-Score":
    return "grey" if is_fin_reit else ("green" if val >= 3.0 else ("red" if val < 1.8 else "grey"))
  if metric_name == "Times Interest Earned (TIE)":
    return "green" if val >= 3.0 else ("red" if val < 1.5 else "grey")
  if metric_name in ("Current Ratio (CR)", "Quick Ratio (QR)", "OCFCL (Op. Cash Flow / Curr. Liab.)"):
    return "grey" if is_fin_reit else ("green" if val >= 1.2 else ("red" if val < 0.8 else "grey"))
  if metric_name == "Debt-to-Equity (D/E)" and is_fin_reit:
    return "grey"
  if pd.notna(peer_med) and peer_med != 0:
    ratio = val / abs(peer_med)
    if direction == "peer_low":
      return "green" if ratio <= 0.85 else ("red" if ratio >= 1.25 else "grey")
    return "green" if ratio >= 1.15 else ("red" if ratio <= 0.80 else "grey")
  return "grey"


def style_tier_df(df, meta_list, ticker_a, ticker_b, peer_medians, fin_a, fin_b):
  color_map = {
      "green": "background-color: rgba(15, 157, 88, 0.18); color: #0f7a46; font-weight: 600;",
      "red": "background-color: rgba(219, 68, 55, 0.18); color: #a8281c; font-weight: 600;",
      "grey": "background-color: rgba(128, 128, 128, 0.12); color: #5f6368;",
  }
  styles = pd.DataFrame("", index=df.index, columns=df.columns)
  for r_idx, meta in enumerate(meta_list):
    med = peer_medians[r_idx] if peer_medians is not None else np.nan
    for col, is_fin in [(ticker_a, fin_a), (ticker_b, fin_b)]:
      if col in df.columns:
        tag = classify_cell(meta["name"], meta["val_a" if col == ticker_a else "val_b"], meta["dir"], med, is_fin)
        styles.loc[r_idx, col] = color_map[tag]
  return df.style.apply(lambda _: styles, axis=None)


@st.cache_data(ttl=3600)
def compute_pair_stats_cached(ticker_a, ticker_b, lookback_period, include_peers):
  data, usd_to_sgd = get_pair_data(ticker_a, ticker_b, lookback_period)
  inc_a, bs_a, cf_a, info_a = get_financials(ticker_a)
  inc_b, bs_b, cf_b, info_b = get_financials(ticker_b)

  _, p_value, _ = coint(data["A"], data["B"])
  model = sm.OLS(data["A"], sm.add_constant(data["B"])).fit()
  hedge_ratio = float(model.params["B"])
  spread = data["A"] - hedge_ratio * data["B"]
  half_life_days = calculate_half_life(spread)
  z_score = (spread - spread.rolling(30).mean()) / spread.rolling(30).std()

  spread_vol_20 = float(spread.diff().rolling(20).std().iloc[-1])
  spread_vol_60 = float(spread.diff().rolling(60).std().iloc[-1])
  vol_ratio = (spread_vol_20 / spread_vol_60) if (pd.notna(spread_vol_20) and pd.notna(spread_vol_60) and spread_vol_60 > 0) else np.nan

  try:
    adf_pval = float(adfuller(spread.dropna())[1])
  except Exception:
    adf_pval = np.nan
  roll_corr_30 = float(data["A"].pct_change().rolling(30).corr(data["B"].pct_change()).iloc[-1])

  ratios_a = compute_tiered_ratios(inc_a, bs_a, cf_a, info_a)
  ratios_b = compute_tiered_ratios(inc_b, bs_b, cf_b, info_b)
  peer_medians = [np.nan] * len(ratios_a)
  if include_peers:
    peers, _ = get_sector_peers(info_a, ticker_a, ticker_b)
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
    peer_medians = [float(np.median(v)) if v else np.nan for v in all_peer_vals]

  return {
      "data": data, "usd_to_sgd": usd_to_sgd,
      "inc_a": inc_a, "bs_a": bs_a, "cf_a": cf_a, "info_a": info_a,
      "inc_b": inc_b, "bs_b": bs_b, "cf_b": cf_b, "info_b": info_b,
      "p_value": float(p_value), "hedge_ratio": hedge_ratio,
      "half_life_days": half_life_days, "z_score": z_score,
      "adf_pval": adf_pval, "roll_corr_30": roll_corr_30,
      "vol_ratio": vol_ratio,
      "ratios_a": ratios_a, "ratios_b": ratios_b, "peer_medians": peer_medians,
      "earn_a": get_next_earnings_str(ticker_a), "earn_b": get_next_earnings_str(ticker_b),
  }


def compute_valuation_snapshot(cf, info, r_disc=0.10, g_term=0.03):
  ocf = get_val(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"], 0)
  capex_raw = get_val(cf, ["Capital Expenditure"], 0)
  capex = abs(capex_raw) if pd.notna(capex_raw) else np.nan
  fcf = (ocf - capex) if (pd.notna(ocf) and pd.notna(capex)) else np.nan

  info = info or {}
  mkt_cap = info.get("marketCap", np.nan)
  pe_trailing = info.get("trailingPE", np.nan)
  pe_forward = info.get("forwardPE", np.nan)

  div_raw = info.get("dividendYield", np.nan)
  price = info.get("currentPrice") or info.get("regularMarketPrice", np.nan)
  if pd.notna(div_raw):
    div_yield_pct = float(div_raw * 100.0) if div_raw < 0.25 else float(div_raw)
  else:
    div_rate = info.get("dividendRate", np.nan)
    div_yield_pct = (div_rate / price * 100.0) if (pd.notna(div_rate) and pd.notna(price) and price > 0) else np.nan

  low_52 = info.get("fiftyTwoWeekLow", np.nan)
  high_52 = info.get("fiftyTwoWeekHigh", np.nan)
  target_mean = info.get("targetMeanPrice", np.nan)
  target_low = info.get("targetLowPrice", np.nan)
  target_high = info.get("targetHighPrice", np.nan)
  rec_key = (info.get("recommendationKey") or "N/A").replace("_", " ").title()
  short_name = info.get("shortName") or ""

  fcf_yield = safe_div(fcf, mkt_cap) * 100 if (pd.notna(fcf) and pd.notna(mkt_cap) and mkt_cap > 0) else np.nan
  spread_rg = r_disc - g_term
  implied_val_m = (fcf * (1 + g_term) / spread_rg) / 1e6 if (pd.notna(fcf) and fcf > 0 and spread_rg > 0.01) else np.nan
  mkt_cap_m = mkt_cap / 1e6 if pd.notna(mkt_cap) else np.nan
  implied_upside_pct = ((implied_val_m - mkt_cap_m) / mkt_cap_m * 100) if (pd.notna(implied_val_m) and pd.notna(mkt_cap_m) and mkt_cap_m > 0) else np.nan

  street_upside_pct = (
      (target_mean - price) / price * 100.0
      if (pd.notna(target_mean) and pd.notna(price) and price > 0)
      else np.nan
  )

  return {
      "short_name": short_name,
      "fcf_m": fcf / 1e6 if pd.notna(fcf) else np.nan,
      "fcf_yield": fcf_yield,
      "pe_trailing": pe_trailing,
      "pe_forward": pe_forward,
      "div_yield_pct": div_yield_pct,
      "implied_upside_pct": implied_upside_pct,
      "price": price,
      "low_52": low_52,
      "high_52": high_52,
      "target_mean": target_mean,
      "target_low": target_low,
      "target_high": target_high,
      "street_upside_pct": street_upside_pct,
      "rec_key": rec_key,
  }


def plot_price_target_bar(ticker, snap, ccy_sym):
  fig = go.Figure()
  if pd.notna(snap["low_52"]) and pd.notna(snap["high_52"]):
    fig.add_trace(go.Scatter(x=[snap["low_52"], snap["high_52"]], y=[ticker, ticker], mode="lines",
                             line=dict(color="#9aa0a6", width=8), name="52W Range"))
  if pd.notna(snap["price"]):
    fig.add_trace(go.Scatter(x=[snap["price"]], y=[ticker], mode="markers",
                             marker=dict(color="#1a73e8", size=14), name="Current"))
  if pd.notna(snap["target_mean"]):
    fig.add_trace(go.Scatter(x=[snap["target_mean"]], y=[ticker], mode="markers",
                             marker=dict(color="#0f9d58", size=14, symbol="diamond"), name="Target (Context)"))
  fig.update_layout(height=150, margin=dict(l=20, r=20, t=25, b=25),
                    legend=dict(orientation="h", y=1.25), xaxis_title=f"Price ({ccy_sym})")
  return fig


def compute_forecasts(inc, bs):
  revs = [get_val(inc, ["Total Revenue", "Operating Revenue"], i) for i in range(min(3, inc.shape[1]))]
  revs = [r for r in revs if pd.notna(r) and r > 0]
  if not revs:
    return None
  latest_rev = revs[0]
  growth_rate = float(np.clip((revs[0] / revs[-1]) ** (1.0 / (len(revs) - 1)) - 1.0, -0.15, 0.35)) if len(revs) >= 2 else 0.05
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

  ar_ratios = []
  for i in range(min(3, min(inc.shape[1], bs.shape[1]))):
    r_i = get_val(inc, ["Total Revenue", "Operating Revenue"], i)
    ar_i = get_val(bs, ["Receivables", "Accounts Receivable"], i)
    if pd.notna(r_i) and pd.notna(ar_i) and r_i > 0:
      ar_ratios.append(ar_i / r_i)
  avg_ar_pct = float(np.mean(ar_ratios)) if ar_ratios else np.nan

  return {
      "fwd_rev": fwd_rev / 1e6,
      "growth_pct": growth_rate * 100,
      "fwd_opex": (fwd_rev * avg_opex_pct) / 1e6 if pd.notna(avg_opex_pct) else np.nan,
      "opex_pct": avg_opex_pct * 100 if pd.notna(avg_opex_pct) else np.nan,
      "fwd_ar": (fwd_rev * avg_ar_pct) / 1e6 if pd.notna(avg_ar_pct) else np.nan,
      "dso_days": avg_ar_pct * 365 if pd.notna(avg_ar_pct) else np.nan,
  }


def analyze_ticker_news(ticker):
  pos_words = ["beat", "beats", "surge", "surges", "jump", "rally", "record", "growth", "upgrade", "strong", "profit", "gain", "bull", "outperform", "dividend", "soar", "rise", "boost", "buy", "top"]
  neg_words = ["miss", "misses", "drop", "drops", "fall", "plunge", "lawsuit", "fine", "downgrade", "weak", "loss", "cut", "bear", "slump", "warn", "probe", "recall", "decline", "risk", "crash", "sell"]
  parsed, raw_scores = [], []
  try:
    for item in yf.Ticker(ticker).news[:8]:
      content = item.get("content", {})
      title = content.get("title") or item.get("title", "Headline")
      link = content.get("canonicalUrl", {}).get("url") or item.get("link", "#")
      t_low = title.lower()
      s = max(-2, min(2, sum(1 for w in pos_words if w in t_low) - sum(1 for w in neg_words if w in t_low)))
      raw_scores.append(s)
      tag = "🟢 Positive" if s > 0 else ("🔴 Negative" if s < 0 else "⚪ Neutral")
      parsed.append((tag, title, link))
  except Exception:
    pass
  bullish_pct = float(np.clip(((np.mean(raw_scores) + 2.0) / 4.0) * 100.0, 0.0, 100.0)) if raw_scores else 50.0
  return parsed, bullish_pct


def format_stmt(df):
  if df is None or df.empty:
    return pd.DataFrame({"Message": ["No data"]})
  df_clean = df.copy()
  df_clean.columns = [c.strftime("%Y-%m-%d") if hasattr(c, "strftime") else str(c) for c in df_clean.columns]
  return df_clean.map(lambda x: f"{x / 1e6:,.1f}M" if isinstance(x, (int, float)) and pd.notna(x) else x)


# --- FRAGMENTS FOR SCOPED UI UPDATES ---
@st.fragment
def render_statements_fragment(ticker_a, ticker_b, bs_a, inc_a, cf_a, bs_b, inc_b, cf_b):
  try:
    with st.expander(f"📂 Open Raw Statements ({ticker_a} vs {ticker_b})", expanded=False):
      stmt_choice = st.radio(
          "Statement:",
          ["Balance Sheet", "Income Statement", "Cash Flow Statement"],
          horizontal=True,
          key=f"stmt_radio_{ticker_a}_{ticker_b}",
      )
      t1, t2 = st.tabs([f"{ticker_a}", f"{ticker_b}"])
      t1.dataframe(format_stmt(bs_a if stmt_choice == "Balance Sheet" else inc_a if stmt_choice == "Income Statement" else cf_a), use_container_width=True)
      t2.dataframe(format_stmt(bs_b if stmt_choice == "Balance Sheet" else inc_b if stmt_choice == "Income Statement" else cf_b), use_container_width=True)
  except Exception as exc:
    st.warning(f"Statements fragment unavailable: {exc}")


@st.fragment
def render_valuation_fragment(ticker_a, ticker_b, cf_a, info_a, cf_b, info_b, ccy_a, ccy_b):
  try:
    with st.container(border=True):
      st.caption("Analyst targets are **context only**—never override Z-score mean-reversion exits.")
      v1, v2 = st.columns(2)
      r_disc = v1.slider(
          "Illustrative Discount Rate (r)",
          0.06, 0.16, 0.10, 0.005,
          key=f"r_disc_{ticker_a}_{ticker_b}",
      )
      g_term = v2.slider(
          "Illustrative Terminal Growth (g)",
          0.00, 0.06, 0.03, 0.005,
          key=f"g_term_{ticker_a}_{ticker_b}",
      )
      snap_a = compute_valuation_snapshot(cf_a, info_a, r_disc, g_term)
      snap_b = compute_valuation_snapshot(cf_b, info_b, r_disc, g_term)

      val_df = pd.DataFrame([
          {"Metric": "Trailing P/E", ticker_a: f"{snap_a['pe_trailing']:.1f}x" if pd.notna(snap_a["pe_trailing"]) else "N/A",
           ticker_b: f"{snap_b['pe_trailing']:.1f}x" if pd.notna(snap_b["pe_trailing"]) else "N/A"},
          {"Metric": "Forward P/E", ticker_a: f"{snap_a['pe_forward']:.1f}x" if pd.notna(snap_a["pe_forward"]) else "N/A",
           ticker_b: f"{snap_b['pe_forward']:.1f}x" if pd.notna(snap_b["pe_forward"]) else "N/A"},
          {"Metric": "FCF (OCF - CapEx)", ticker_a: f"{snap_a['fcf_m']:,.0f}M" if pd.notna(snap_a["fcf_m"]) else "N/A",
           ticker_b: f"{snap_b['fcf_m']:,.0f}M" if pd.notna(snap_b["fcf_m"]) else "N/A"},
          {"Metric": "FCF Yield", ticker_a: f"{snap_a['fcf_yield']:.1f}%" if pd.notna(snap_a["fcf_yield"]) else "N/A",
           ticker_b: f"{snap_b['fcf_yield']:.1f}%" if pd.notna(snap_b["fcf_yield"]) else "N/A"},
          {"Metric": "Dividend Yield", ticker_a: f"{snap_a['div_yield_pct']:.2f}%" if pd.notna(snap_a["div_yield_pct"]) else "N/A",
           ticker_b: f"{snap_b['div_yield_pct']:.2f}%" if pd.notna(snap_b["div_yield_pct"]) else "N/A"},
          {"Metric": "1-Stage FCF Sanity Upside", ticker_a: f"{snap_a['implied_upside_pct']:+.1f}%" if pd.notna(snap_a["implied_upside_pct"]) else "N/A",
           ticker_b: f"{snap_b['implied_upside_pct']:+.1f}%" if pd.notna(snap_b["implied_upside_pct"]) else "N/A"},
      ])
      st.dataframe(val_df, use_container_width=True, hide_index=True)

      p1, p2 = st.columns(2)
      p1.plotly_chart(
          plot_price_target_bar(ticker_a, snap_a, ccy_a),
          use_container_width=True,
          key=f"price_target_bar_{ticker_a}_{ticker_b}_a",
      )
      p2.plotly_chart(
          plot_price_target_bar(ticker_b, snap_b, ccy_b),
          use_container_width=True,
          key=f"price_target_bar_{ticker_a}_{ticker_b}_b",
      )

      st.markdown("##### Analyst Consensus Summary (12-Month Context)")

      def fmt_upside(pct):
        if pd.isna(pct):
          return "N/A"
        return f"{pct:+.1f}%" + (" (essentially flat)" if abs(pct) < 1.5 else "")

      def fmt_target(snap, ccy):
        if pd.isna(snap["target_mean"]):
          return "N/A"
        if pd.notna(snap["target_low"]) and pd.notna(snap["target_high"]):
          return f"{ccy} {snap['target_mean']:.2f} (Range: {snap['target_low']:.2f}–{snap['target_high']:.2f})"
        return f"{ccy} {snap['target_mean']:.2f}"

      name_a = f"{snap_a['short_name']} ({ticker_a})" if snap_a.get("short_name") else ticker_a
      name_b = f"{snap_b['short_name']} ({ticker_b})" if snap_b.get("short_name") else ticker_b
      st.dataframe(pd.DataFrame([
          {"Metric": "Current Price", name_a: f"{ccy_a} {snap_a['price']:.2f}" if pd.notna(snap_a["price"]) else "N/A",
           name_b: f"{ccy_b} {snap_b['price']:.2f}" if pd.notna(snap_b["price"]) else "N/A"},
          {"Metric": "Street Consensus Target", name_a: fmt_target(snap_a, ccy_a), name_b: fmt_target(snap_b, ccy_b)},
          {"Metric": "Implied 12-Month Upside", name_a: fmt_upside(snap_a["street_upside_pct"]), name_b: fmt_upside(snap_b["street_upside_pct"])},
          {"Metric": "Consensus Rating", name_a: snap_a["rec_key"], name_b: snap_b["rec_key"]},
      ]), use_container_width=True, hide_index=True)
  except Exception as exc:
    st.warning(f"Valuation fragment unavailable: {exc}")


# --- 2. EXECUTION ENGINE (WITH SESSION PERSISTENCE) ---
if run_btn:
  if not ticker_a or not ticker_b or ticker_a == ticker_b:
    st.error("Please enter two different valid stock tickers.")
    st.stop()

  with st.spinner(f"Fetching prices, statements, peers & news for {ticker_a} & {ticker_b}..."):
    stats = compute_pair_stats_cached(ticker_a, ticker_b, lookback, include_industry)
    news_a, sent_score_a = analyze_ticker_news(ticker_a)
    news_b, sent_score_b = analyze_ticker_news(ticker_b)

  if len(stats["data"]) < 60:
    st.error("Not enough overlapping price data found. Check your ticker symbols (e.g., add '.SI' for SGX stocks).")
    st.stop()

  st.query_params["pair"] = f"{ticker_a}-{ticker_b}"
  st.session_state["last_run"] = {
      "ticker_a": ticker_a, "ticker_b": ticker_b,
      "capital_sgd": capital_sgd, "fee_per_order": fee_per_order,
      "include_industry": include_industry, "allow_fractional": allow_fractional,
      "stats": stats,
      "news_a": news_a, "sent_score_a": sent_score_a,
      "news_b": news_b, "sent_score_b": sent_score_b,
  }

run = st.session_state["last_run"]
if run:
  ticker_a, ticker_b = run["ticker_a"], run["ticker_b"]
  capital_sgd, fee_per_order = run["capital_sgd"], run["fee_per_order"]
  include_industry, allow_fractional = run["include_industry"], run["allow_fractional"]
  stats = run["stats"]
  data, usd_to_sgd = stats["data"], stats["usd_to_sgd"]
  inc_a, bs_a, cf_a, info_a = stats["inc_a"], stats["bs_a"], stats["cf_a"], stats["info_a"]
  inc_b, bs_b, cf_b, info_b = stats["inc_b"], stats["bs_b"], stats["cf_b"], stats["info_b"]
  p_value, hedge_ratio = stats["p_value"], stats["hedge_ratio"]
  half_life_days, z_score = stats["half_life_days"], stats["z_score"]
  adf_pval, roll_corr_30, vol_ratio = stats["adf_pval"], stats["roll_corr_30"], stats["vol_ratio"]
  ratios_a, ratios_b, peer_medians = stats["ratios_a"], stats["ratios_b"], stats["peer_medians"]
  news_a, sent_score_a = run["news_a"], run["sent_score_a"]
  news_b, sent_score_b = run["news_b"], run["sent_score_b"]

  latest_z = float(z_score.iloc[-1])
  price_a, price_b = float(data["A"].iloc[-1]), float(data["B"].iloc[-1])

  ccy_a, period_a = get_statement_meta(inc_a, info_a)
  ccy_b, period_b = get_statement_meta(inc_b, info_b)
  fin_a = is_fin_or_reit(ticker_a, info_a)
  fin_b = is_fin_or_reit(ticker_b, info_b)

  st.caption(
      f"Data check — **{ticker_a}**: {ccy_a} (FY {period_a}, next earn: {stats['earn_a']}) • "
      f"**{ticker_b}**: {ccy_b} (FY {period_b}, next earn: {stats['earn_b']}) • "
      f"ADF p={adf_pval:.3f} • 30d corr={roll_corr_30:.2f} • Vol ratio (20/60d)={vol_ratio:.2f}"
  )
  if ccy_a != ccy_b:
    st.warning(f"⚠️ **Reporting Currency Mismatch:** {ticker_a} reports in {ccy_a} and {ticker_b} in {ccy_b}.")

  # --- 2. TRADE BLUEPRINT + ROUND-TRIP FEE CALCULATOR ---
  st.subheader("2. Trade Blueprint (Sizing & Hold Time)", anchor="2-trade-blueprint-sizing-hold-time")

  is_sgx = ticker_a.endswith(".SI") and ticker_b.endswith(".SI")
  currency_sym = "S$" if is_sgx else "US$"
  gross_deployable_cap = capital_sgd if is_sgx else (capital_sgd / usd_to_sgd)

  weight_a = 1.0 / (1.0 + abs(hedge_ratio))
  weight_b = abs(hedge_ratio) / (1.0 + abs(hedge_ratio))
  gross_alloc_b = gross_deployable_cap * weight_b

  if st.session_state["use_custom_rt_fee"]:
    round_trip_fees = float(st.session_state["calc_rt_fee_override"])
    borrow_cost = float(st.session_state["calc_borrow_override"])
  else:
    round_trip_fees = float(fee_per_order * 4.0)
    borrow_cost = 0.0

  total_friction = round_trip_fees + borrow_cost
  hurdle_pct = (total_friction / gross_deployable_cap * 100.0) if gross_deployable_cap > 0 else 0.0
  net_deployable_cap = max(gross_deployable_cap - total_friction, 0.0)
  net_capital_sgd = net_deployable_cap if is_sgx else (net_deployable_cap * usd_to_sgd)

  alloc_a, alloc_b = net_deployable_cap * weight_a, net_deployable_cap * weight_b
  alloc_a_sgd, alloc_b_sgd = net_capital_sgd * weight_a, net_capital_sgd * weight_b
  shares_a = (alloc_a / price_a) if allow_fractional else np.floor(alloc_a / price_a)
  shares_b = (alloc_b / price_b) if allow_fractional else np.floor(alloc_b / price_b)

  if pd.notna(half_life_days) and 1 <= half_life_days <= 180:
    hl_rounded = int(round(half_life_days))
    hold_text, hl_metric = f"~{hl_rounded} to {hl_rounded * 2} trading days", f"~{hl_rounded} days"
    max_hold_note = f"Time-stop: ~{hl_rounded * 2} trading days"
  else:
    hold_text, hl_metric = "Unpredictable (drifting)", "N/A"
    max_hold_note = "Time-stop: N/A"

  with st.container(border=True):
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Cointegration p-value", f"{p_value:.4f}", delta="Valid (<0.05)" if p_value < 0.05 else "Weak")
    m2.metric("Current Z-Score", f"{latest_z:.2f} σ")
    m3.metric("Typical Half-Life", hl_metric)
    m4.metric("Net Budget", f"S${net_capital_sgd:.0f} ({currency_sym}{net_deployable_cap:.2f})")
    m5.metric("Total Friction Hurdle", f"{currency_sym}{total_friction:.2f} ({hurdle_pct:.1f}%)")

    b_fee, b_calc, b_dl, b_status = st.columns([1.05, 0.95, 1.05, 1.95])
    if b_fee.button("Round-Trip Fee", use_container_width=True):
      st.session_state["show_fee_breakdown"] = not st.session_state["show_fee_breakdown"]

    with b_calc.popover("Calculator", use_container_width=True):
      c_comm = st.number_input(f"Commission / order ({currency_sym})", min_value=0.0, step=0.25, value=float(st.session_state["calc_comm_per_order"]))
      c_plat = st.number_input(f"Platform / clearing / order ({currency_sym})", min_value=0.0, step=0.25, value=float(st.session_state["calc_platform_per_order"]))
      c_bps = st.number_input("Extra leg fee (bps)", min_value=0.0, step=1.0, value=float(st.session_state["calc_pct_bps"]))
      c_fx = st.number_input(f"Est. FX fee ({currency_sym})", min_value=0.0, step=0.50, value=float(st.session_state["calc_fx_fee"]))
      c_apr = st.number_input("Short borrow (% APR)", min_value=0.0, step=0.25, value=float(st.session_state["calc_short_apr_pct"]))
      c_days = st.number_input("Hold (trading days)", min_value=1, max_value=365, step=1, value=int(st.session_state["calc_hold_days"]))

      preview_rt = 4.0 * (c_comm + c_plat) + 4.0 * gross_deployable_cap * (c_bps / 10_000.0) + c_fx
      preview_borrow = gross_alloc_b * (c_apr / 100.0) * (c_days / 252.0)
      st.caption(f"Preview RT: **{currency_sym}{preview_rt:.2f}** + Borrow: **{currency_sym}{preview_borrow:.2f}**")

      ac1, ac2 = st.columns(2)
      if ac1.button("Price It In", type="primary", use_container_width=True):
        st.session_state.update({
            "use_custom_rt_fee": True,
            "calc_comm_per_order": c_comm, "calc_platform_per_order": c_plat,
            "calc_pct_bps": c_bps, "calc_fx_fee": c_fx,
            "calc_short_apr_pct": c_apr, "calc_hold_days": c_days,
            "calc_rt_fee_override": preview_rt, "calc_borrow_override": preview_borrow,
        })
        st.rerun()
      if ac2.button("Reset", use_container_width=True):
        st.session_state["use_custom_rt_fee"] = False
        st.rerun()

    memo_csv = pd.DataFrame([{
        "pair": f"{ticker_a}/{ticker_b}",
        "coint_p": round(p_value, 4),
        "adf_p": round(adf_pval, 4) if pd.notna(adf_pval) else None,
        "z_score": round(latest_z, 2),
        "half_life_days": round(half_life_days, 1) if pd.notna(half_life_days) else None,
        "vol_ratio_20_60": round(vol_ratio, 2) if pd.notna(vol_ratio) else None,
        "friction_hurdle_pct": round(hurdle_pct, 2),
        "next_earn_a": stats["earn_a"],
        "next_earn_b": stats["earn_b"],
    }]).to_csv(index=False)
    b_dl.download_button(
        "Export CSV",
        memo_csv,
        file_name=f"{ticker_a}_{ticker_b}_triage.csv",
        use_container_width=True,
        key=f"export_csv_{ticker_a}_{ticker_b}",
    )

    if st.session_state["use_custom_rt_fee"]:
      b_status.success(f"Custom friction priced in: {currency_sym}{round_trip_fees:.2f} RT + {currency_sym}{borrow_cost:.2f} borrow")
    else:
      b_status.caption("Default 4-leg fee estimate. Use Calculator to price in FX, bps, or borrow.")

    if st.session_state["show_fee_breakdown"]:
      st.info(f"RT Orders: {currency_sym}{round_trip_fees:.2f} • Borrow: {currency_sym}{borrow_cost:.2f} • Gross: {currency_sym}{gross_deployable_cap:.2f} → Net: {currency_sym}{net_deployable_cap:.2f}")

    st.divider()
    if hurdle_pct > 2.0:
      st.warning(f"💸 **High Fee Drag ({hurdle_pct:.1f}%):** Spread must revert > {hurdle_pct:.1f}% to break even.")
    if p_value >= 0.05:
      st.warning(f"⚠️ **Weak Cointegration (p = {p_value:.3f}):** Screening/paper context only.")
    if pd.notna(vol_ratio) and vol_ratio >= 1.5:
      st.warning(f"⚡ **Volatility Spike ({vol_ratio:.2f}x):** 20d spread vol is elevated vs 60d; consider smaller size.")

    if latest_z >= 0:
      short_tick, long_tick = ticker_a, ticker_b
      short_ccy, long_ccy = alloc_a, alloc_b
      short_sgd, long_sgd = alloc_a_sgd, alloc_b_sgd
      short_sh, long_sh = shares_a, shares_b
      short_px, long_px = price_a, price_b
    else:
      long_tick, short_tick = ticker_a, ticker_b
      long_ccy, short_ccy = alloc_a, alloc_b
      long_sgd, short_sgd = alloc_a_sgd, alloc_b_sgd
      long_sh, short_sh = shares_a, shares_b
      long_px, short_px = price_a, price_b

    b1, b2, b3 = st.columns(3)
    qty_fmt = "{:.3f}" if allow_fractional else "{:.0f}"
    with b1:
      st.success(f"### 1️⃣ BUY (Long) {long_tick}\n* **Amount:** S${long_sgd:.2f} ({currency_sym}{long_ccy:.2f})\n* **Qty:** ~{qty_fmt.format(long_sh)} @ {currency_sym}{long_px:.2f}")
    with b2:
      st.error(f"### 2️⃣ SHORT (Sell) {short_tick}\n* **Amount:** S${short_sgd:.2f} ({currency_sym}{short_ccy:.2f})\n* **Qty:** ~{qty_fmt.format(short_sh)} @ {currency_sym}{short_px:.2f}")
    with b3:
      st.warning(f"### 3️⃣ HOLD & EXIT\n* **Hold:** {hold_text}\n* **TP:** 0.0σ • **SL:** ±3.5σ • **{max_hold_note}**")

  # --- 3. TIERED FUNDAMENTAL SCHEDULES ---
  st.subheader("3. Fundamental Health Schedules (By Priority Tier)", anchor="3-fundamental-health-schedules-by-priority-tier")
  st.caption("Legend: 🟢 Healthy / Outperforming • ⚪ Neutral / Peer-Inline / N/A • 🔴 Stress / Lagging (banks & REITs guarded).")

  for tier_key in [
      "Tier 1: Distress & Solvency",
      "Tier 2: Core Operating Profitability",
      "Tier 3: Margin & Cash Generation",
      "Tier 4: Asset Turnover & Efficiency",
  ]:
    with st.container(border=True):
      h_col, pop_col = st.columns([3, 1.3])
      h_col.markdown(f"#### {tier_key}")
      tier_indices = [i for i, r in enumerate(ratios_a) if r["tier"] == tier_key]
      with pop_col.popover("📐 Formulas", use_container_width=True):
        for idx in tier_indices:
          item = ratios_a[idx]
          st.markdown(f"**{item['name']}**")
          st.latex(item["latex"])
          st.caption(f"{item['what']} — {item['why']}")

      rows, meta, meds = [], [], []
      for idx in tier_indices:
        ra, rb, med = ratios_a[idx], ratios_b[idx], peer_medians[idx]
        fmt = ra["fmt"]
        rows.append({
            "Metric": ra["name"],
            ticker_a: fmt.format(ra["val"]) if pd.notna(ra["val"]) else "N/A",
            ticker_b: fmt.format(rb["val"]) if pd.notna(rb["val"]) else "N/A",
            **({"Industry Median": fmt.format(med) if pd.notna(med) else "N/A"} if include_industry else {}),
            "Summary": ra["what"],
        })
        meta.append({"name": ra["name"], "dir": ra["dir"], "val_a": ra["val"], "val_b": rb["val"]})
        meds.append(med)
      st.dataframe(
          style_tier_df(pd.DataFrame(rows), meta, ticker_a, ticker_b, meds if include_industry else None, fin_a, fin_b),
          use_container_width=True,
          hide_index=True,
      )

  # --- 4. FORWARD PROJECTIONS (AFTER TIER 4) ---
  st.subheader("4. 1-Year Forward Financial Projections", anchor="4-1-year-forward-financial-projections")
  fc_a, fc_b = compute_forecasts(inc_a, bs_a), compute_forecasts(inc_b, bs_b)
  if fc_a and fc_b:
    with st.container(border=True):
      st.dataframe(pd.DataFrame([
          {"Line Item": "Forecasted Revenue", ticker_a: f"{ccy_a} {fc_a['fwd_rev']:,.1f}M ({fc_a['growth_pct']:+.1f}%)",
           ticker_b: f"{ccy_b} {fc_b['fwd_rev']:,.1f}M ({fc_b['growth_pct']:+.1f}%)"},
          {"Line Item": "Forecasted OpEx", ticker_a: f"{ccy_a} {fc_a['fwd_opex']:,.1f}M ({fc_a['opex_pct']:.1f}%)" if pd.notna(fc_a["fwd_opex"]) else "N/A",
           ticker_b: f"{ccy_b} {fc_b['fwd_opex']:,.1f}M ({fc_b['opex_pct']:.1f}%)" if pd.notna(fc_b["fwd_opex"]) else "N/A"},
          {"Line Item": "Forecasted AR", ticker_a: f"{ccy_a} {fc_a['fwd_ar']:,.1f}M (~{fc_a['dso_days']:.0f}d)" if pd.notna(fc_a["fwd_ar"]) else "N/A",
           ticker_b: f"{ccy_b} {fc_b['fwd_ar']:,.1f}M (~{fc_b['dso_days']:.0f}d)" if pd.notna(fc_b["fwd_ar"]) else "N/A"},
      ]), use_container_width=True, hide_index=True)

  # --- 5. HISTORICAL STATEMENTS ---
  st.subheader("5. Historical Financial Statements Explorer", anchor="5-historical-financial-statements-explorer")
  render_statements_fragment(ticker_a, ticker_b, bs_a, inc_a, cf_a, bs_b, inc_b, cf_b)

  # --- 6. Z-SCORE CHART ---
  st.subheader("6. Rolling 30-Day Spread Z-Score", anchor="6-rolling-30-day-spread-z-score")
  fig = go.Figure()
  fig.add_trace(go.Scatter(x=z_score.index, y=z_score, mode="lines", name="Z-Score", line=dict(color="#4285F4", width=2)))
  fig.add_hline(y=2.0, line_dash="dash", line_color="#DB4437", annotation_text="+2.0σ")
  fig.add_hline(y=-2.0, line_dash="dash", line_color="#0F9D58", annotation_text="-2.0σ")
  fig.add_hline(y=0.0, line_dash="dot", line_color="gray")
  fig.update_layout(height=320, margin=dict(l=20, r=20, t=20, b=20), yaxis_title="σ")
  st.plotly_chart(fig, use_container_width=True, key=f"zscore_chart_{ticker_a}_{ticker_b}")

  # --- 7. VALUATION, IMPLIED EXPECTATIONS & TARGET CONTEXT (AFTER Z-SCORE) ---
  st.subheader("7. Valuation, Implied Expectations & Target Context", anchor="7-valuation-implied-expectations-targets")
  render_valuation_fragment(ticker_a, ticker_b, cf_a, info_a, cf_b, info_b, ccy_a, ccy_b)

  # --- 8. SENTIMENT ---
  st.subheader("8. Overall Market Sentiment & News Breakdown", anchor="8-overall-market-sentiment-news-breakdown")
  with st.container(border=True):
    s1, s2, s3 = st.columns(3)
    diff_sent = sent_score_a - sent_score_b
    mood = lambda p: "Bullish" if p >= 60 else ("Bearish" if p <= 40 else "Neutral")
    s1.metric(f"{ticker_a} Sentiment", f"{sent_score_a:.0f}% ({mood(sent_score_a)})", delta=f"{sent_score_a-50:+.0f}%")
    s2.metric(f"{ticker_b} Sentiment", f"{sent_score_b:.0f}% ({mood(sent_score_b)})", delta=f"{sent_score_b-50:+.0f}%")
    edge = "Balanced" if abs(diff_sent) < 5 else (f"{ticker_a} Favored" if diff_sent > 0 else f"{ticker_b} Favored")
    s3.metric("Relative Edge", edge, delta=f"{diff_sent:+.0f}%")

  n1, n2 = st.columns(2)
  for col, ticker, items in [(n1, ticker_a, news_a), (n2, ticker_b, news_b)]:
    with col:
      st.markdown(f"**Recent Headlines for {ticker}**")
      if not items:
        st.write("No recent headlines found.")
      for tag, title, link in items:
        st.markdown(f"- **{tag}** — [{title}]({link})")

          
