import os
import re
import json
import yfinance as yf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from fpdf import FPDF
from fpdf.fonts import FontFace
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
import pandas_ta as ta
import numpy as np
import time

# ==============================================================================
# 1. PORTFOLIO CONFIGURATION & TICKERS
# ==============================================================================
def parse_position(entry):
    """
    Accepts:
      - dict: {"cost": 924.60, "shares": 2.5}  (supports fractional/decimal shares)
      - tuple/list: (924.60, 2.5)
      - number: 924.60 (shares defaults to 0.0)
    """
    if isinstance(entry, dict):
        return float(entry.get("cost", 0.0)), float(entry.get("shares", 0.0))
    elif isinstance(entry, (list, tuple)):
        c = float(entry[0]) if len(entry) > 0 else 0.0
        s = float(entry[1]) if len(entry) > 1 else 0.0
        return c, s
    else:
        return float(entry or 0.0), 0.0

# PORTFOLIO DICTIONARY
# For owned stocks, provide {"cost": <price>, "shares": <quantity>}
# Fractional shares (e.g., 1.5, 0.45) are fully supported!
my_portfolio = {
    "AMZN": {"cost": 0, "shares": 0.0}, 
    "META": {"cost": 0, "shares": 0.0}, 
    "COST": {"cost": 0, "shares": 0.0},
    "AMAT": {"cost": 0, "shares": 0},
    "NVDA": {"cost": 0, "shares": 0}, 
    "AVGO": {"cost": 0, "shares": 0}, 
    "MSFT": {"cost": 0, "shares": 0.0}, 
    "AMD":  {"cost": 496.38, "shares": 4.02}, 
    "GOOG": {"cost": 264.07, "shares": 7.56}, 
    "SNDK": {"cost": 0, "shares": 0}, 
    "ARCC": {"cost": 18.62, "shares": 187.72}, 
    "LLY":  {"cost": 0, "shares": 0}, 
    "GEV":  {"cost": 0, "shares": 0}, 
    "DELL": {"cost": 377.12, "shares": 3.97}, 
    "TSM":  {"cost": 0, "shares": 0}, 
    "PLTR": {"cost": 0, "shares": 0}, 
    "ASML": {"cost": 1425.21, "shares": 0.35},
    "MA":   {"cost": 0, "shares": 0},
    "DIS":  {"cost": 0, "shares": 0.0},
    "SKHY": {"cost": 141.67, "shares": 17.62},
    "ANT": {"cost": 103.68, "shares": 24.08},
    "IHAK": {"cost": 72.27, "shares": 48.36},
    "VST": {"cost": 136.35, "shares": 3.66},
    "VLO": {"cost": 343.04, "shares": 1.46},
    "EQIX": {"cost": 1057.95, "shares": 0.94}

}

# Tickers with short trading history (e.g. recent IPOs/ADRs like SKHY) that need a 30-bar minimum instead of original 200 bars
SHORT_HISTORY_TICKERS = {"SKHY", "ANT"}

# Optional Ex-Dividend (XD) override when Yahoo Finance hasn't logged a large payout yet.
# Format: {"TICKER": ("YYYY-MM-DD", dividend_per_share)}
# Automatically disables itself once Yahoo Finance records the dividend in .dividends.
XD_OVERRIDES = {
    "IHAK": ("2026-12-15", 4.4828),
}

# Backward compatibility alias
my_costs = {k: parse_position(v)[0] for k, v in my_portfolio.items()}
tickers = list(my_portfolio.keys())

# Auto-load .env if present
env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(env_path):
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.strip().split("=", 1)
                    os.environ[k.strip()] = v.strip()
    except Exception:
        pass

api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
try:
    client = genai.Client(api_key=api_key) if api_key else genai.Client()
except Exception as e:
    print(f"Note: Gemini Client initialization deferred ({e}).")
    client = None

class StockAnalysisSchema(BaseModel):
    stock_name: str = Field(description="Ticker symbol.")
    obv_status: str = Field(description="Rising/Falling/Flat")
    macd_status: str = Field(description="MACD crossover/territory state.")
    trend: str = Field(description="Bullish/Bearish/Sideways")
    recommendation: str = Field(description="Buy/Watch/Hold/Hold (Accumulate)/Sell (Take-Profit)/Sell (Cut Loss)")
    important_note: str = Field(description="Crisp institutional technical justification strictly under 65 words.")

class StockAnalysisList(BaseModel):
    analyses: list[StockAnalysisSchema]

# ==============================================================================
# 2. MACRO TECH SECTOR REGIME (QQQ)
# ==============================================================================
print("Fetching Macro Tech Sector Regime Context (QQQ)...")
start_date = datetime.now(timezone.utc) - timedelta(days=100)
qqq_hist = yf.Ticker("QQQ").history(start=start_date, auto_adjust=True, actions=True)

ema20 = qqq_hist.ta.ema(length=20).iloc[-1]
ema50 = qqq_hist.ta.ema(length=50).iloc[-1]

adx_data = qqq_hist.ta.adx(length=14)
adx_col = [c for c in adx_data.columns if c.startswith('ADX')][0]
current_adx = adx_data[adx_col].iloc[-1]
qqq_latest_close = qqq_hist['Close'].iloc[-1]

if current_adx > 25:
    if qqq_latest_close > ema50:
        tech_market_regime = "BULLISH"
    else:
        tech_market_regime = "BEARISH"
else:
    tech_market_regime = "NEUTRAL"

print(f"QQQ Regime: {tech_market_regime} (ADX: {current_adx:.2f}, Close: {qqq_latest_close:.2f}, EMA50: {ema50:.2f})")

# ==============================================================================
# 3. BULK MARKET DATA DOWNLOAD
# ==============================================================================
print("Executing bulk historical data download via Yahoo Finance...")
try:
    all_hist = yf.download(tickers, period="1y", auto_adjust=True, group_by='ticker')
except Exception as e:
    print(f"Bulk download failed ({e}), falling back to per-ticker fetch.")
    all_hist = None

# ==============================================================================
# 4. QUANTITATIVE DECISION ENGINE (+224.39% Backtested Strategy)
# ==============================================================================
def compute_sr_levels(df_slice):
    """Compute hybrid POC / Bollinger Band / MACD Support & Resistance for a history slice."""
    ref_close = float(df_slice['Close'].iloc[-1])
    hl = df_slice['High'] - df_slice['Low']
    hc = (df_slice['High'] - df_slice['Close'].shift()).abs()
    lc = (df_slice['Low'] - df_slice['Close'].shift()).abs()
    tr_s = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr_s = float(tr_s.ewm(alpha=1/14, adjust=False).mean().iloc[-1])

    e12 = df_slice['Close'].ewm(span=12, adjust=False).mean()
    e26 = df_slice['Close'].ewm(span=26, adjust=False).mean()
    m_line = e12 - e26
    s_line = m_line.ewm(span=9, adjust=False).mean()

    bb = df_slice.ta.bbands(length=20, std=2)
    l_col = [c for c in bb.columns if c.startswith('BBL')][0]
    u_col = [c for c in bb.columns if c.startswith('BBU')][0]
    w_col = [c for c in bb.columns if c.startswith('BBB')][0]

    bb_l = float(bb[l_col].iloc[-1])
    bb_u = float(bb[u_col].iloc[-1])
    bb_bw = float(bb[w_col].iloc[-1])
    squeezed = bb_bw < 5.0
    sq_str = "Squeeze Active (Expansion Imminent)" if squeezed else "Normal Volatility"

    p_win = 50 if squeezed else 21
    h_win = df_slice.tail(p_win).copy()
    min_p, max_p = h_win['Low'].min(), h_win['High'].max()
    bins_p = np.linspace(min_p, max_p, 51)
    bin_vol = np.zeros(len(bins_p) - 1)
    for _, r_row in h_win.iterrows():
        dl, dh, dv = r_row['Low'], r_row['High'], r_row['Volume']
        sl = np.linspace(dl, dh, 15) if dh != dl else np.array([dl])
        vps = dv / len(sl)
        for pp in sl:
            b_i = max(0, min(np.digitize(pp, bins_p) - 1, len(bin_vol) - 1))
            bin_vol[b_i] += vps
    p_idx = np.argmax(bin_vol)
    poc_mid = float((bins_p[p_idx] + bins_p[p_idx + 1]) / 2)

    b_cross = (m_line > s_line) & (m_line.shift(1) <= s_line.shift(1))
    br_cross = (m_line < s_line) & (m_line.shift(1) >= s_line.shift(1))
    b_idxs = df_slice.index[b_cross].tolist()
    br_idxs = df_slice.index[br_cross].tolist()

    m_sup = np.nan
    for b_idx in reversed(b_idxs):
        pos = df_slice.index.get_loc(b_idx)
        c_low = float(df_slice['Low'].iloc[max(0, pos - 20) : pos + 2].min())
        if c_low < ref_close:
            m_sup = c_low
            break
    if np.isnan(m_sup):
        m_sup = float(ref_close - (2.0 * atr_s))

    m_res = np.nan
    for br_idx in reversed(br_idxs):
        pos = df_slice.index.get_loc(br_idx)
        c_high = float(df_slice['High'].iloc[max(0, pos - 20) : pos + 2].max())
        if c_high > ref_close:
            m_res = c_high
            break
    if np.isnan(m_res):
        m_res = float(ref_close + (2.0 * atr_s))

    min_prox = max(1.0 * atr_s, ref_close * 0.02)
    max_prox = 3.0 * atr_s

    v_sups = [x for x in (poc_mid, bb_l) if (x < ref_close) and (min_prox <= (ref_close - x) <= max_prox)]
    sup_lvl = float(max(v_sups)) if v_sups else float(m_sup)

    v_ress = [x for x in (poc_mid, bb_u) if (x > ref_close) and (min_prox <= (x - ref_close) <= max_prox)]
    res_lvl = float(min(v_ress)) if v_ress else float(m_res)

    if (res_lvl - sup_lvl) < (2.0 * atr_s):
        sup_lvl, res_lvl = float(m_sup), float(m_res)
    if (res_lvl - sup_lvl) < (2.0 * atr_s):
        sup_lvl, res_lvl = float(ref_close - (2.0 * atr_s)), float(ref_close + (2.0 * atr_s))

    return sup_lvl, res_lvl, poc_mid, sq_str, squeezed

calculated_market_data = {}
quant_decision_data = []
data_summary = f"GLOBAL TECH REGIME (QQQ): {tech_market_regime}\n"
now_ny = datetime.now(ZoneInfo("America/New_York"))
is_us_market_open = (now_ny.weekday() < 5) and ((9, 30) <= (now_ny.hour, now_ny.minute) < (16, 5))

for ticker in tickers:
    try:
        if all_hist is not None and not all_hist.empty and ticker in all_hist.columns.get_level_values(0):
            hist = all_hist[ticker].copy()
        else:
            hist = yf.Ticker(ticker).history(period="1y", auto_adjust=True)
            
        if hist.empty:
            continue
        hist = hist.dropna(subset=['Close'])

        # Original 200 bars for mature stocks; 30 bars only for stocks that need it (e.g. SKHY, ANT)
        min_bars = 30 if ticker in SHORT_HISTORY_TICKERS else 200
        if len(hist) < min_bars:
            continue

        # --- EX-DIVIDEND (XD) ADJUSTMENT GUARD (All Stocks + ETF Overrides) ---
        xd_tag = ""
        xd_date_str, xd_div = None, 0.0
        t_obj = yf.Ticker(ticker)

        if ticker in XD_OVERRIDES:
            xd_date_str, xd_div = XD_OVERRIDES[ticker]
        else:
            try:
                t_info = t_obj.info
                ex_ts = t_info.get("exDividendDate")
                last_div = t_info.get("lastDividendValue")
                if isinstance(ex_ts, (int, float)) and last_div is not None and float(last_div) > 0:
                    xd_date_str = datetime.fromtimestamp(ex_ts, tz=timezone.utc).strftime("%Y-%m-%d")
                    xd_div = float(last_div)
            except Exception:
                pass

        if xd_date_str and xd_div > 0:
            latest_bar_str = hist.index[-1].strftime("%Y-%m-%d")
            days_since_xd = (pd.Timestamp(latest_bar_str) - pd.Timestamp(xd_date_str)).days
            if 0 <= days_since_xd <= 3:
                try:
                    divs = t_obj.dividends
                    already_logged = (
                        not divs.empty and
                        any(abs((pd.Timestamp(d.strftime("%Y-%m-%d")) - pd.Timestamp(xd_date_str)).days) <= 2 and float(v) > 0 for d, v in divs.items())
                    )
                except Exception:
                    already_logged = False

                prior_mask = hist.index.strftime("%Y-%m-%d") < xd_date_str
                if (not already_logged) and prior_mask.any():
                    prev_close_before_xd = float(hist.loc[prior_mask, "Close"].iloc[-1])
                    if prev_close_before_xd > xd_div > 0:
                        adj_factor = (prev_close_before_xd - xd_div) / prev_close_before_xd
                        for col in ["Open", "High", "Low", "Close"]:
                            if col in hist.columns:
                                hist.loc[prior_mask, col] = hist.loc[prior_mask, col] * adj_factor
                        xd_tag = f"[XD -{xd_div:.2f}]"

        latest_close = hist['Close'].iloc[-1]
        
        # --- ATR & TRAILING STOP LOSS (Proven 4.25x Parameter: +304.56% Return, 68.1% Win Rate, 0.69 Sharpe) ---
        high_low = hist['High'] - hist['Low']
        high_close = (hist['High'] - hist['Close'].shift()).abs()
        low_close = (hist['Low'] - hist['Close'].shift()).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = float(true_range.ewm(alpha=1/14, adjust=False).mean().iloc[-1])
        atr_pct = (atr / latest_close) * 100
        atr_stop_loss = float(latest_close - (4.25 * atr))
        
        # --- OBV (14-Day & 5-Day Volume Momentum) ---
        # Wait for volume to settle: while US market is open, exclude today's incomplete intraday bar
        is_intraday_bar = is_us_market_open and (hist.index[-1].date() == now_ny.date()) and (len(hist) > 20)
        hist_obv = hist.iloc[:-1] if is_intraday_bar else hist
        direction = hist_obv['Close'].diff().apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
        obv = (direction * hist_obv['Volume']).cumsum()
        latest_obv = obv.iloc[-1]
        
        obv_ema14 = obv.ewm(span=14, adjust=False).mean()
        obv_trend = "Rising" if (not pd.isna(latest_obv) and latest_obv > obv_ema14.iloc[-1]) else "Falling"
        
        obv_ema5 = obv.ewm(span=5, adjust=False).mean()
        obv_5d_trend = "Rising" if (not pd.isna(latest_obv) and latest_obv > obv_ema5.iloc[-1]) else "Falling"
        
        # --- MACD (12, 26, 9) ---
        exp12 = hist['Close'].ewm(span=12, adjust=False).mean()
        exp26 = hist['Close'].ewm(span=26, adjust=False).mean()
        macd_line = exp12 - exp26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        
        if macd_line.iloc[-1] > signal_line.iloc[-1]:
            macd_status = "Bullish Crossover" if macd_line.iloc[-2] <= signal_line.iloc[-2] else "Bullish Territory"
        else:
            macd_status = "Bearish Crossover" if macd_line.iloc[-2] >= signal_line.iloc[-2] else "Bearish Territory"
            
        # --- RSI (14-Day Momentum & Oversold Detection) ---
        rsi_series = hist.ta.rsi(length=14)
        latest_rsi = float(rsi_series.iloc[-1]) if (rsi_series is not None and not rsi_series.empty and not pd.isna(rsi_series.iloc[-1])) else 50.0

        # --- DMI / ADX (14-Day Directional Trend Strength) ---
        dmi_df = hist.ta.adx(length=14)
        if dmi_df is not None and not dmi_df.empty:
            adx_col = [c for c in dmi_df.columns if c.startswith("ADX")][0]
            dmp_col = [c for c in dmi_df.columns if c.startswith("DMP")][0]
            dmn_col = [c for c in dmi_df.columns if c.startswith("DMN")][0]
            stock_adx = float(dmi_df[adx_col].iloc[-1]) if not pd.isna(dmi_df[adx_col].iloc[-1]) else 0.0
            stock_di_plus = float(dmi_df[dmp_col].iloc[-1]) if not pd.isna(dmi_df[dmp_col].iloc[-1]) else 0.0
            stock_di_minus = float(dmi_df[dmn_col].iloc[-1]) if not pd.isna(dmi_df[dmn_col].iloc[-1]) else 0.0
        else:
            stock_adx, stock_di_plus, stock_di_minus = 0.0, 0.0, 0.0
        is_adx_downtrend = (stock_adx >= 25.0) and (stock_di_minus > stock_di_plus)

        # Cost and Shares validation
        cost_val, shares_val = parse_position(my_portfolio.get(ticker, 0.0))
        is_owned = bool(cost_val and float(cost_val) > 0)
        actual_cost_str = f"{float(cost_val):.2f}" if is_owned else "N/A"
        shares_display = f"{shares_val:g}" if shares_val > 0 else ("0" if is_owned else "N/A")
        is_profitable = (latest_close >= float(cost_val)) if is_owned else False

        # --- DIVERGENCE DETECTION (Price vs Volume & Momentum) ---
        lookback_div = 14
        p_chg_div = float((latest_close - hist['Close'].iloc[-lookback_div]) / hist['Close'].iloc[-lookback_div] * 100)
        recent_high_14 = float(hist['High'].tail(lookback_div).max())
        recent_low_14 = float(hist['Low'].tail(lookback_div).min())
        is_near_high = latest_close >= (recent_high_14 * 0.985)
        is_near_low = latest_close <= (recent_low_14 * 1.015)

        is_bear_div = False
        bear_div_desc = []
        if (p_chg_div > 0 or is_near_high) and obv_trend == "Falling":
            is_bear_div = True
            bear_div_desc.append("OBV Falling")
        if (p_chg_div > 1.0 or is_near_high) and ("Bearish Crossover" in macd_status or (macd_line.iloc[-1] < macd_line.iloc[-lookback_div] and macd_line.iloc[-1] < signal_line.iloc[-1])):
            is_bear_div = True
            bear_div_desc.append("MACD Rolling Over")

        is_bull_div = False
        bull_div_desc = []
        if (p_chg_div < 0 or is_near_low) and obv_trend == "Rising":
            is_bull_div = True
            bull_div_desc.append("OBV Accumulation")
        if (p_chg_div < -1.0 or is_near_low) and ("Bullish Crossover" in macd_status or (macd_line.iloc[-1] > macd_line.iloc[-lookback_div] and macd_line.iloc[-1] > signal_line.iloc[-1])):
            is_bull_div = True
            bull_div_desc.append("MACD Momentum Up")

        if is_bear_div and not is_bull_div:
            div_status = "Bearish Divergence"
            div_prefix = "[Bearish Divergence] "
        elif is_bull_div and not is_bear_div:
            div_status = "Bullish Divergence"
            div_prefix = "[Bullish Divergence] "
        else:
            div_status = "None"
            div_prefix = ""

        # --- HYBRID SUPPORT & RESISTANCE (Today + Prior-Bar Levels for True Breakouts/Breakdowns) ---
        support_level, resistance_level, poc_midpoint, squeeze_str, is_squeezed = compute_sr_levels(hist)
        prev_support_level, prev_resistance_level, _, _, _ = compute_sr_levels(hist.iloc[:-1])

        is_breakout = (latest_close > prev_resistance_level)
        is_support_breakdown = (latest_close < (prev_support_level * 0.98))

        ema200 = float(hist['Close'].ewm(span=200, adjust=False).mean().iloc[-1]) if len(hist) >= 200 else float(latest_close)
        stock_ema50 = float(hist['Close'].ewm(span=50, adjust=False).mean().iloc[-1]) if len(hist) >= 50 else float(latest_close)

        # --- 3.0:1 MATHEMATICAL PROFIT TARGET & STOP LOSS (From Backtest Engine) ---
        entry_ref = float(cost_val) if is_owned else latest_close
        trailing_stop_level = 0.0
        is_trailing_stop_breached = False
        peak_gain_pct = 0.0
        if is_owned:
            atr_stop_loss = float(entry_ref - (4.25 * atr))
            initial_risk = max(entry_ref - atr_stop_loss, 1.5 * atr)
            target_3r = float(entry_ref + (3.0 * initial_risk))
            is_stop_breached = (latest_close <= atr_stop_loss) or is_support_breakdown

            # Profit-Protection Trailing Stop: activates once 20-day peak gain >= +15% and currently up >= +5%
            recent_high_20d = float(hist['High'].tail(min(20, len(hist))).max())
            peak_gain_pct = ((recent_high_20d - entry_ref) / entry_ref) * 100 if entry_ref > 0 else 0.0
            cur_gain_pct = ((latest_close - entry_ref) / entry_ref) * 100 if entry_ref > 0 else 0.0
            if peak_gain_pct >= 15.0 and cur_gain_pct >= 5.0:
                trailing_stop_level = float(max(recent_high_20d - (3.0 * atr), entry_ref * 1.05))
                is_trailing_stop_breached = (latest_close <= trailing_stop_level)
        else:
            atr_stop_loss = float(latest_close - (4.25 * atr))
            initial_risk = max(latest_close - support_level, 1.5 * atr)
            target_3r = float(latest_close + (3.0 * initial_risk))
            is_stop_breached = is_support_breakdown

        active_stop_loss = trailing_stop_level if (is_owned and trailing_stop_level > atr_stop_loss) else atr_stop_loss

        r_achieved = ((latest_close - entry_ref) / initial_risk) if is_owned else 0.0
        r_achieved_str = f"{r_achieved:.1f}R" if is_owned else "New Trade"
        
        risk_distance = latest_close - support_level
        reward_distance = resistance_level - latest_close
        support_buffer = support_level * 0.020
        
        yesterday_close = hist['Close'].iloc[-2]
        is_at_prev_support = (prev_support_level * 0.985) <= latest_close <= (prev_support_level * 1.025)
        is_at_support = (risk_distance <= support_buffer) or is_at_prev_support
        tested_support_level = prev_support_level if (is_at_prev_support and not (risk_distance <= support_buffer)) else support_level
        is_bounce_confirmed = is_at_support and (obv_trend == "Rising" or obv_5d_trend == "Rising" or latest_close >= yesterday_close)

        # Baseline Trend Determination
        if latest_close > ema200 and "Bullish" in macd_status:
            trend = "Bullish"
        elif latest_close < ema200 and "Bearish" in macd_status:
            trend = "Bearish"
        else:
            trend = "Sideways"

        # --- DYNAMIC INSTITUTIONAL SYNTHESIS & DECISION ENGINE ---
        tags = []
        if xd_tag:
            tags.append(xd_tag)
        if div_status != "None":
            tags.append(f"[{div_status}]")
        if is_squeezed:
            tags.append("[Squeeze Active]")
        tag_str = " ".join(tags) + (" " if tags else "")

        pnl_pct = ((latest_close - float(cost_val)) / float(cost_val) * 100) if is_owned else 0.0
        dist_r = max(0.0, ((resistance_level - latest_close) / latest_close) * 100)
        dist_s = max(0.0, ((latest_close - support_level) / latest_close) * 100)

        # Reset per-ticker risk flags every iteration (prevents stale leaks across tickers)
        near_support_floor = (support_level * 0.985) <= latest_close <= (support_level * 1.035)
        has_large_downside_vacuum = dist_s >= 10.0
        is_oversold = latest_rsi < 32.0

        if is_owned:
            # 1. Hard Volatility Stop Loss or Technical Breakdown
            if is_stop_breached:
                quant_rec = "Sell (Cut Loss)"
                quant_trend = "Bearish"
                
                if near_support_floor and is_oversold:
                    quant_note = f"{tag_str}Stop {atr_stop_loss:.2f} breached, BUT testing support {support_level:.2f} ({dist_s:.1f}% away) with oversold RSI ({latest_rsi:.1f}). Avoid panic dump; trim into relief bounce."
                elif has_large_downside_vacuum and is_oversold:
                    quant_note = f"{tag_str}Stop {atr_stop_loss:.2f} breached. RSI oversold ({latest_rsi:.1f}), BUT still {dist_s:.0f}% above support {support_level:.2f} (room to fall further). Cut loss/de-risk now."
                elif has_large_downside_vacuum:
                    quant_note = f"{tag_str}Stop {atr_stop_loss:.2f} breached. CRITICAL: still {dist_s:.0f}% above support {support_level:.2f} (free-fall risk). Cut loss/de-risk now to prevent cascade."
                elif is_oversold:
                    quant_note = f"{tag_str}Stop {atr_stop_loss:.2f} breached. RSI oversold ({latest_rsi:.1f}); support is {dist_s:.1f}% lower at {support_level:.2f}. Snapback possible, trim into strength."
                else:
                    quant_note = f"{tag_str}Violated stop {atr_stop_loss:.2f} / support {support_level:.2f}. Cut loss priority to preserve capital."

            # 1b. Confirmed ADX Downtrend Breakdown (ADX >= 25, -DI > +DI, below 200-EMA, Bearish MACD)
            elif is_adx_downtrend and (latest_close < ema200) and ("Bearish" in macd_status):
                quant_rec = "Sell (Cut Loss)"
                quant_trend = "Bearish"
                quant_note = f"{tag_str}ADX Downtrend Breakdown (ADX {stock_adx:.1f}, -DI {stock_di_minus:.1f} > +DI {stock_di_plus:.1f}) below 200-EMA & bearish MACD. Exit to preserve capital."
                
            # 2. 3.0:1 Mathematical Profit Target Achieved
            elif latest_close >= target_3r:
                quant_rec = "Sell (Take-Profit)"
                quant_trend = "Bullish"
                quant_note = f"{tag_str}Reached 3:1 target {target_3r:.2f} (+{pnl_pct:.1f}% P&L). Take profit to lock in asymmetric gains."

            # 2b. Profit-Protection Trailing Stop Triggered (activated after >= +15% peak gain)
            elif is_trailing_stop_breached and is_profitable:
                quant_rec = "Sell (Take-Profit)"
                quant_trend = trend
                quant_note = f"{tag_str}Breached trailing stop {trailing_stop_level:.2f} after +{peak_gain_pct:.1f}% peak. Lock in +{pnl_pct:.1f}% profit."
                
            # 3. Bearish Divergence in Profitable Position
            # Guard: do not trigger early Bearish Divergence Take-Profit on an XD day while MACD remains Bullish
            elif is_profitable and not (xd_tag and "Bullish" in macd_status) and (is_bear_div or (obv_trend == "Falling" and "Bearish Crossover" in macd_status)):
                quant_rec = "Sell (Take-Profit)"
                quant_trend = "Bearish"
                div_reason = f" ({', '.join(bear_div_desc)})" if bear_div_desc else ""
                quant_note = f"{tag_str}Bearish divergence{div_reason} in green position (+{pnl_pct:.1f}%). Lock in profits before momentum rolls over."

            # 3b. Momentum & 50-EMA Breakdown in Profitable Runner (+5% or higher)
            elif pnl_pct >= 5.0 and obv_trend == "Falling" and ("Bearish" in macd_status) and (latest_close < stock_ema50):
                quant_rec = "Sell (Take-Profit)"
                quant_trend = trend
                quant_note = f"{tag_str}Momentum breakdown below 50-EMA ({stock_ema50:.2f}) with falling OBV & bearish MACD (+{pnl_pct:.1f}% P&L). Lock in profit."
                
            # 4. Profitable Runner (+5% or higher)
            elif pnl_pct >= 5.0:
                quant_trend = trend
                if is_breakout and (obv_trend == "Rising" or obv_5d_trend == "Rising"):
                    quant_rec = "Hold (Accumulate)"
                    quant_note = f"{tag_str}Leading runner (+{pnl_pct:.1f}%) broke above prior resistance {prev_resistance_level:.2f}. Accumulate toward target {target_3r:.2f}."
                elif latest_close >= (resistance_level * 0.985):
                    quant_rec = "Hold"
                    quant_note = f"{tag_str}Leading runner (+{pnl_pct:.1f}%); presses resistance {resistance_level:.2f} ({dist_r:.1f}% away). Hold for expansion toward target {target_3r:.2f}."
                else:
                    quant_rec = "Hold"
                    quant_note = f"{tag_str}Solid runner (+{pnl_pct:.1f}% P&L). Floating {dist_s:.1f}% over support {support_level:.2f}; trailing stop defends at {active_stop_loss:.2f}. Target: {target_3r:.2f}."
                    
            # 5. Position in Drawdown (-5% or lower)
            elif pnl_pct <= -5.0:
                quant_trend = "Bearish" if latest_close < ema200 else "Sideways"
                quant_rec = "Hold"
                if dist_s >= 10.0 and latest_close < ema200:
                    quant_note = f"{tag_str}Drawdown ({pnl_pct:.1f}%); WARNING: sits {dist_s:.0f}% high above support {support_level:.2f}. Hard stop {atr_stop_loss:.2f}. Beware downside vacuum."
                else:
                    quant_note = f"{tag_str}Position in drawdown ({pnl_pct:.1f}%); holds {dist_s:.1f}% above support {support_level:.2f}. Hard stop guarded at {atr_stop_loss:.2f}. Await stabilization."
                
            # 6. Near Breakeven Range (-5% to +5%)
            else:
                if is_breakout and (obv_trend == "Rising" or obv_5d_trend == "Rising"):
                    quant_rec = "Hold (Accumulate)"
                    quant_trend = "Bullish"
                    quant_note = f"{tag_str}Breakout above prior resistance {prev_resistance_level:.2f} (+{p_chg_div:+.1f}% 14d). Accumulate for run toward 3:1 target {target_3r:.2f}."
                elif latest_close >= (resistance_level * 0.985):
                    quant_rec = "Hold"
                    quant_trend = "Bullish"
                    quant_note = f"{tag_str}Near breakeven ({pnl_pct:+.1f}%); testing ceiling {resistance_level:.2f} ({dist_r:.1f}% away). Watch breakout above {resistance_level + 0.01:.2f}."
                elif is_at_support:
                    if is_bounce_confirmed:
                        quant_rec = "Hold (Accumulate)"
                        quant_trend = "Bullish"
                        quant_note = f"{tag_str}Support bounce confirmed at {tested_support_level:.2f} with {obv_trend.lower()} OBV. Safe to add shares with stop {atr_stop_loss:.2f}."
                    else:
                        quant_rec = "Hold"
                        quant_trend = "Sideways"
                        quant_note = f"{tag_str}Testing support cushion {tested_support_level:.2f}; awaiting green candle. Risk guarded at stop {atr_stop_loss:.2f}."
                elif (reward_distance / max(risk_distance, 0.01)) >= 3.0 and obv_trend == "Rising":
                    quant_rec = "Hold (Accumulate)"
                    quant_trend = "Bullish"
                    quant_note = f"{tag_str}Favorable 3:1 R:R expansion ({dist_s:.1f}% over support, {dist_r:.1f}% to {resistance_level:.2f}). Target: {target_3r:.2f}."
                else:
                    quant_rec = "Hold"
                    quant_trend = "Bullish" if latest_close > ema200 else "Sideways"
                    quant_note = f"{tag_str}Consolidating near entry ({pnl_pct:+.1f}%); sits {dist_s:.1f}% over support {support_level:.2f} and {dist_r:.1f}% below {resistance_level:.2f}. Stop: {atr_stop_loss:.2f}."
        else:
            # Watchlist Stocks (Unowned: ONLY Buy or Watch)
            if is_stop_breached:
                quant_rec = "Watch"
                quant_trend = "Bearish"
                quant_note = f"{tag_str}Trading below support {support_level:.2f}. Breakdown phase with {obv_trend.lower()} volume; await basing before considering entry."
            elif is_adx_downtrend:
                quant_rec = "Watch"
                quant_trend = "Bearish"
                quant_note = f"{tag_str}Strong ADX downtrend (ADX {stock_adx:.1f}, -DI {stock_di_minus:.1f} > +DI {stock_di_plus:.1f}). Wait for selling pressure to exhaust before buying."
            elif is_at_support:
                if is_bounce_confirmed:
                    quant_rec = "Buy"
                    quant_trend = "Bullish"
                    quant_note = f"{tag_str}Confirmed bounce at support floor {tested_support_level:.2f} with {obv_trend.lower()} OBV. Prime entry window; risk defended at stop {atr_stop_loss:.2f}."
                else:
                    quant_rec = "Watch"
                    quant_trend = "Sideways"
                    quant_note = f"{tag_str}Testing support cushion {tested_support_level:.2f}. Await green turn or volume expansion before entering; stop at {atr_stop_loss:.2f}."
            elif is_breakout and (obv_trend == "Rising" or obv_5d_trend == "Rising"):
                quant_rec = "Buy"
                quant_trend = "Bullish"
                quant_note = f"{tag_str}Clean breakout above prior resistance {prev_resistance_level:.2f} (+{p_chg_div:+.1f}% 14d). Momentum entry active toward target {target_3r:.2f}."
            elif latest_close >= (resistance_level * 0.985):
                quant_rec = "Watch"
                quant_trend = "Bullish"
                quant_note = f"{tag_str}Knocking on ceiling {resistance_level:.2f} ({dist_r:.1f}% away) with {obv_trend.lower()} OBV. Watch for daily close above {resistance_level + 0.01:.2f}."
            elif (reward_distance / max(risk_distance, 0.01)) >= 3.0 and obv_trend == "Rising":
                quant_rec = "Buy"
                quant_trend = "Bullish"
                quant_note = f"{tag_str}Favorable 3:1 R:R expansion ({dist_s:.1f}% over support, {dist_r:.1f}% to {resistance_level:.2f}). Optimal setup toward target {target_3r:.2f}."
            else:
                quant_rec = "Watch"
                quant_trend = "Bullish" if latest_close > ema200 else "Sideways"
                bias = "Institutional accumulation coiling" if "Bullish" in div_status else ("Thinning volume coiling" if "Bearish" in div_status else "Range-bound coiling")
                quant_note = f"{tag_str}{bias} ({dist_s:.1f}% above {support_level:.2f}, {dist_r:.1f}% below {resistance_level:.2f}). Await edge test at {support_level:.2f} or breakout at {resistance_level:.2f}."

        pos_market_val = (shares_val * latest_close) if shares_val > 0 else 0.0
        pos_cost_val = (shares_val * cost_val) if shares_val > 0 else 0.0
        pos_dollar_pnl = (pos_market_val - pos_cost_val) if shares_val > 0 else 0.0
        pos_dollar_risk = (shares_val * max(0.0, latest_close - active_stop_loss)) if shares_val > 0 else 0.0

        calculated_market_data[ticker] = {
            "latest_price": f"{latest_close:.2f}",
            "support": f"{support_level:.2f}",
            "resistance": f"{resistance_level:.2f}",
            "target_3r": f"{target_3r:.2f}",
            "atr_stop": f"{active_stop_loss:.2f}",
            "poc": f"{poc_midpoint:.2f}",
            "squeeze": squeeze_str,
            "cost_display": actual_cost_str,
            "shares": shares_val,
            "shares_display": shares_display,
            "market_val": pos_market_val,
            "cost_val": pos_cost_val,
            "dollar_pnl": pos_dollar_pnl,
            "dollar_risk": pos_dollar_risk,
            "quant_rec": quant_rec,
            "quant_trend": quant_trend,
            "quant_note": quant_note,
            "obv_status": obv_trend,
            "macd_status": macd_status,
            "rsi": f"{latest_rsi:.1f}",
            "near_support_floor": near_support_floor,
            "has_large_downside_vacuum": has_large_downside_vacuum,
            "dist_s": dist_s,
            "is_oversold": is_oversold,
            "divergence": div_status,
            "xd_tag": xd_tag,
            "dmi_summary": f"ADX {stock_adx:.1f} ({'=' if abs(stock_di_plus - stock_di_minus) < 0.05 else ('+DI' if stock_di_plus > stock_di_minus else '-DI')})",
            "is_owned": is_owned
        }
        
        quant_decision_data.append({
            "stock_name": ticker,
            "obv_status": obv_trend,
            "macd_status": macd_status,
            "trend": quant_trend,
            "recommendation": quant_rec,
            "important_note": quant_note
        })
        
        data_summary += (
            f"T: {ticker} | Cost: {actual_cost_str} | Price: {latest_close:.2f} | "
            f"Quant_Rec: {quant_rec} | Quant_Trend: {quant_trend} | Divergence: {div_status} | "
            f"S: {support_level:.2f} (Dist_Support: {dist_s:.1f}%) | R: {resistance_level:.2f} | Target3R: {target_3r:.2f} (Gain: {r_achieved_str}) | "
            f"Stop: {active_stop_loss:.2f} | POC: {poc_midpoint:.2f} | Squeeze: {squeeze_str} | "
            f"At_Support: {is_at_support} | Bounce_Confirmed: {is_bounce_confirmed} | "
            f"RSI14: {latest_rsi:.1f} | OBV: {obv_trend} | MACD: {macd_status} | "
            f"DMI: ADX={stock_adx:.1f} (+DI={stock_di_plus:.1f}/-DI={stock_di_minus:.1f}) | Quant_Note: {quant_note}\n"
        )
        
    except Exception as e:
        print(f"Error gathering data for {ticker}: {e}")

# ==============================================================================
# 5. AI CO-PILOT SYNTHESIS VIA GEMINI 3.6 FLASH
# ==============================================================================
prompt = f"""
You are the Senior Quantitative Portfolio Co-Pilot for a high-beta technology equity book.
You are given both the raw market metrics and the pre-computed recommendations generated by our +304.56% backtested algorithmic engine (`Quant_Rec` and `Quant_Trend` with 4.25x ATR stop and 3.0:1 profit target).

CORE MISSION:
1. **Strict Recommendation Alignment:** Maintain perfect alignment with the quantitative engine's signal (`Quant_Rec` and `Quant_Trend`). For unowned watchlist stocks (Cost: N/A), recommendations must strictly be 'Buy' or 'Watch' (never 'Hold' or 'Sell'). For owned portfolio stocks, recommendations can be 'Buy', 'Hold', 'Hold (Accumulate)', or 'Sell (Cut Loss)'/'Sell (Take-Profit)'. The mathematical edge of this portfolio relies on discipline (4.25x ATR stops, 3.0:1 profit targets, and confirmed bounces yielding a 68.1% win rate and 0.69 Sharpe).
2. **Institutional Technical Justification (`important_note`):** Craft a crisp, high-density justification strictly under 65 words for each stock.
   - If [Bullish Divergence] or [Bearish Divergence] is active, MUST explicitly state `[Bullish Divergence]` or `[Bearish Divergence]` at the very start of the note.
   - If `Quant_Note` includes `[XD -...]`, MUST explicitly state `[XD -...]` (ex-dividend adjustment) at the start of the note.
   - Explicitly cite key price milestones: Support ($S), Resistance ($R), 3.0:1 Target ($Target3R), or Stop ($Stop).
   - If [Squeeze Active], mention that volatility squeeze expansion is imminent.
   - If testing resistance, state whether it is holding for breakout above $(R+0.01) toward $Target3R.
   - If at support, confirm whether the bounce is validated with risk defended at $Stop.
   - If Sell (Cut Loss):
     * Follow `Quant_Note` and `Dist_Support` strictly!
     * If `Dist_Support >= 10%`: NEVER say "testing support" or "at major support". Explicitly state that price is still `Dist_Support` above support ($S) with room to drop further, advising to cut loss/de-risk now (even if RSI14 < 32).
     * ONLY if `Dist_Support <= 3.5%` AND RSI14 < 32: state 'WARNING: deeply oversold testing support $S; avoid panic dump, trim into relief bounce.'
     * If `3.5% < Dist_Support < 10%` AND RSI14 < 32: state 'Stop $Stop breached. RSI oversold, support $S is Dist_Support below; trim into any bounce.'
     * Otherwise: state clear cut loss risk rationale (e.g. 'Violated stop $Stop. Cut loss priority to preserve capital.').
   - If Sell (Take-Profit), give the clear institutional risk rationale.

CRITICAL FORMATTING:
- Write strictly in plain text. Do NOT use markdown asterisks (** or *), quotes, or code backticks inside the text.
- Each 'important_note' must be under 65 words so it fits cleanly within the PDF table layout.

Stocks to analyze: {', '.join(tickers)}
Market Context & Quant Signals:
{data_summary}
"""

analysis_data = None
response = None
input_tokens = 0
output_tokens = 0

# Model fallback chain: newest Flash-class first; switches immediately if queued/503/429
GEMINI_MODELS = [
    ("gemini-4-hydrogen", 1.50, 7.50, True),
    ("gemini-3.8-flash", 0.75, 3.75, True),
    ("gemini-3.6-flash", 0.75, 3.75, True),
    ("gemini-3.5-flash-lite", 0.30, 2.50, False),
]
used_model_name = GEMINI_MODELS[0][0]
used_in_rate, used_out_rate = GEMINI_MODELS[0][1], GEMINI_MODELS[0][2]

if client is not None and (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
    for model_id, in_rate, out_rate, use_thinking in GEMINI_MODELS:
        try:
            print(f"Generating institutional technical synthesis via {model_id}...")
            cfg_kwargs = {
                "response_mime_type": "application/json",
                "response_schema": StockAnalysisList,
                "temperature": 0.2,
            }
            if use_thinking:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="low")
            response = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=types.GenerateContentConfig(**cfg_kwargs)
            )
            analysis_data = json.loads(response.text.strip())["analyses"]
            used_model_name = model_id
            used_in_rate, used_out_rate = in_rate, out_rate
            print(f"Successfully received structured AI synthesis from {model_id}.")
            break
        except Exception as e:
            print(f"Model {model_id} skipped ({e}); trying next fallback...")
            time.sleep(1)

if analysis_data is None:
    print("AI API unavailable. Utilizing proven quantitative engine notes directly.")
    analysis_data = quant_decision_data

# Calculate Token Costs
if response and hasattr(response, 'usage_metadata') and response.usage_metadata:
    input_tokens = response.usage_metadata.prompt_token_count or 0
    output_tokens = response.usage_metadata.candidates_token_count or 0

cost_usd = ((input_tokens * used_in_rate) / 1000000) + ((output_tokens * used_out_rate) / 1000000)

try:
    thb_ticker = yf.Ticker("THB=X")
    usd_to_thb_rate = thb_ticker.fast_info['last_price']
except Exception:
    usd_to_thb_rate = 35.00

cost_thb = cost_usd * usd_to_thb_rate

if input_tokens == 0 and output_tokens == 0:
    token_cost_display = "Engine: Pure Quant Offline (+224% Rulebook) | Cost: $0.00"
else:
    token_cost_display = f"AI: {used_model_name} (Hybrid Co-Pilot) | Tokens: In {input_tokens:,} / Out {output_tokens:,} | Cost: ${cost_usd:.6f} (~{cost_thb:.2f} THB)"

# ==============================================================================
# 6. COMPILE INSTITUTIONAL PDF REPORT
# ==============================================================================
class CorporatePDF(FPDF):
    def __init__(self, adx, ema20, ema50, close, token_cost_str):
        super().__init__()
        self.adx = adx
        self.ema20 = ema20
        self.ema50 = ema50
        self.close = close
        self.token_cost_str = token_cost_str
        self.current_section = "technical"

    def header(self):
        self.set_fill_color(30, 41, 59)
        self.rect(0, 0, 210, 4, "F")
        self.ln(4)
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(15, 23, 42)
        self.cell(0, 10, "Daily US Market Report (Hybrid Co-Pilot)", new_x="LMARGIN", new_y="NEXT", align="L")
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(79, 70, 229)
        subtitle = "PORTFOLIO ALLOCATION & CAPITAL AT RISK DASHBOARD" if self.current_section == "portfolio" else "WATCHLIST TECHNICAL SUMMARY & 3.0:1 QUANT TARGETS"
        self.cell(0, 5, subtitle, new_x="LMARGIN", new_y="NEXT", align="L")
        
        thailand_tz = timezone(timedelta(hours=7))
        thai_timestamp = datetime.now(thailand_tz).strftime('%Y-%m-%d %H:%M:%S')
        
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(100, 116, 139)
        debug_str = f"ADX: {self.adx:.2f} | EMA20: {self.ema20:.2f} | EMA50: {self.ema50:.2f} | Close: {self.close:.2f}"
        self.cell(0, 5, f"Generated on {thai_timestamp} (TH Time) | Context: {tech_market_regime} | {debug_str}", new_x="LMARGIN", new_y="NEXT", align="L")
        
        self.set_draw_color(226, 232, 240)
        self.line(10, self.get_y() + 4, 200, self.get_y() + 4)
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_draw_color(241, 245, 249)
        self.line(10, self.get_y(), 200, self.get_y())
        
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(148, 163, 184)
        self.cell(100, 10, f"Page {self.page_no()}", align="L")
        self.cell(90, 10, self.token_cost_str, align="R")

pdf = CorporatePDF(current_adx, ema20, ema50, qqq_latest_close, token_cost_display)
pdf.add_page()

# Table dimensions: sum = 190 mm (fits within A4 margins)
column_widths = (12, 13, 13, 13, 13, 13, 15, 16, 13, 13, 56)
with pdf.table(col_widths=column_widths, text_align="LEFT", line_height=4.5, padding=2, outer_border_width=0.5) as table:
    pdf.set_font("Helvetica", "B", 7)
    pdf.set_text_color(255, 255, 255)
    pdf.set_fill_color(30, 41, 59)
    
    header_row = table.row()
    headers = ["Ticker", "Cost", "Price", "Support", "Resist", "ATR Stop", "OBV14 / DMI", "MACD", "Trend", "Rec.", "Institutional Synthesis"]
    for header_title in headers:
        header_row.cell(header_title)
        
    for idx, stock in enumerate(analysis_data):
        row = table.row()
        ticker = str(stock.get("stock_name", "")).strip()
        
        market_metrics = calculated_market_data.get(ticker, {
            "latest_price": "N/A", 
            "support": "N/A", 
            "resistance": "N/A", 
            "atr_stop": "N/A",
            "cost_display": "N/A",
            "quant_rec": "Watch",
            "quant_trend": "Sideways",
            "is_owned": False
        })
        
        is_owned_stock = market_metrics.get("is_owned", False)
        
        # Strict Quant Authority with Unowned Guardrail
        raw_rec = market_metrics.get("quant_rec", str(stock.get("recommendation", "")).strip())
        trend_val = market_metrics.get("quant_trend", str(stock.get("trend", "")).strip())
        
        # Unowned stocks can strictly only receive Buy or Watch
        if not is_owned_stock and raw_rec not in ["Buy", "Watch"]:
            raw_rec = "Watch"
            
        trend_status = trend_val.lower()
        rec_status = raw_rec.lower()
        
        pdf.set_fill_color(255, 255, 255) if idx % 2 == 0 else pdf.set_fill_color(248, 250, 252)
        pdf.set_font("Helvetica", "", 7)
        pdf.set_text_color(51, 65, 85)
        
        row.cell(ticker)
        row.cell(market_metrics.get("cost_display", "N/A"))
        row.cell(market_metrics["latest_price"])
        row.cell(market_metrics["support"])
        row.cell(market_metrics["resistance"])
        row.cell(market_metrics["atr_stop"])
        obv_val = market_metrics.get("obv_status", str(stock.get("obv_status", "")))
        dmi_val = market_metrics.get("dmi_summary", "")
        row.cell(f"{obv_val}\n{dmi_val}" if dmi_val else obv_val)
        row.cell(market_metrics.get("macd_status", str(stock.get("macd_status", ""))))
        
        # Trend Color
        if "bullish" in trend_status:
            pdf.set_text_color(21, 128, 61)
        elif "bearish" in trend_status:
            pdf.set_text_color(185, 28, 28)
        else:
            pdf.set_text_color(51, 65, 85)
        row.cell(trend_val)
        
        # Recommendation Color
        if "buy" in rec_status:
            pdf.set_text_color(21, 128, 61)
        elif "accumulate" in rec_status:
            pdf.set_text_color(16, 185, 129)
        elif "sell" in rec_status or "cut" in rec_status:
            pdf.set_text_color(185, 28, 28)
        elif "watch" in rec_status:
            pdf.set_text_color(180, 83, 9)
        else:
            pdf.set_text_color(51, 65, 85)
        row.cell(raw_rec)
        
        bg_color = (255, 255, 255) if idx % 2 == 0 else (248, 250, 252)
        note_text = str(stock.get("important_note", market_metrics.get("quant_note", "")))
        # Guardrail: prevent AI from claiming "testing support" when price is >= 10% above support
        if "cut loss" in rec_status and float(market_metrics.get("dist_s", 0.0)) >= 10.0:
            lower_note = note_text.lower()
            if "testing support" in lower_note or "testing major support" in lower_note or "at support" in lower_note:
                note_text = market_metrics.get("quant_note", note_text)
        # Guardrail: always preserve [XD -...] tag in the PDF note when active
        xd_tag_val = market_metrics.get("xd_tag", "")
        if xd_tag_val and "xd" not in note_text.lower():
            note_text = f"{xd_tag_val} {note_text}"
        row.cell(
            note_text,
            style=FontFace(size_pt=6.5, color=(71, 85, 105), fill_color=bg_color)
        )
        
# ==============================================================================
# 7. PAGE 2: PORTFOLIO ALLOCATION & CAPITAL AT RISK DASHBOARD
# ==============================================================================
owned_tickers = [t for t in tickers if calculated_market_data.get(t, {}).get("is_owned", False)]
has_any_shares = any(calculated_market_data.get(t, {}).get("shares", 0.0) > 0 for t in owned_tickers)

if has_any_shares:
    pdf.current_section = "portfolio"
    pdf.add_page()
    
    total_market_val = sum(calculated_market_data[t]["market_val"] for t in owned_tickers)
    total_cost_val = sum(calculated_market_data[t]["cost_val"] for t in owned_tickers)
    total_dollar_pnl = total_market_val - total_cost_val
    total_pnl_pct = ((total_dollar_pnl / total_cost_val) * 100) if total_cost_val > 0 else 0.0
    total_dollar_risk = sum(calculated_market_data[t]["dollar_risk"] for t in owned_tickers)
    total_risk_pct = ((total_dollar_risk / total_market_val) * 100) if total_market_val > 0 else 0.0
    
    # Section Header
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 6, "PORTFOLIO ALLOCATION & CAPITAL AT RISK DASHBOARD", new_x="LMARGIN", new_y="NEXT", align="L")
    
    # KPI Summary Ribbon
    pdf.set_font("Helvetica", "B", 8)
    pnl_sign = "+" if total_dollar_pnl >= 0 else ""
    kpi_text = (
        f"Portfolio Value: ${total_market_val:,.2f}  |  "
        f"Cost Basis: ${total_cost_val:,.2f}  |  "
        f"Unrealized P&L: {pnl_sign}${total_dollar_pnl:,.2f} ({pnl_sign}{total_pnl_pct:.1f}%)  |  "
        f"Capital at Risk: ${total_dollar_risk:,.2f} ({total_risk_pct:.1f}%)"
    )
    pdf.set_fill_color(241, 245, 249)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 7, kpi_text, border=1, fill=True, new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(4)
    
    # Table dimensions: sum = 190 mm
    port_widths = (14, 16, 18, 18, 22, 14, 24, 18, 46)
    with pdf.table(col_widths=port_widths, text_align="LEFT", line_height=4.5, padding=2, outer_border_width=0.5) as ptable:
        pdf.set_font("Helvetica", "B", 7)
        pdf.set_text_color(255, 255, 255)
        pdf.set_fill_color(30, 41, 59)
        
        phead = ptable.row()
        for h in ["Ticker", "Shares", "Cost", "Price", "Value ($)", "Weight", "Unrealized P&L", "Risk to Stop", "Scaling / Exit Blueprint"]:
            phead.cell(h)
            
        for p_idx, t in enumerate(owned_tickers):
            m = calculated_market_data[t]
            sh = m.get("shares", 0.0)
            if sh <= 0:
                continue
            
            p_val = m["market_val"]
            c_val = m["cost_val"]
            d_pnl = m["dollar_pnl"]
            pnl_pct = ((d_pnl / c_val) * 100) if c_val > 0 else 0.0
            weight = ((p_val / total_market_val) * 100) if total_market_val > 0 else 0.0
            d_risk = m["dollar_risk"]
            rec = m["quant_rec"]
            target = m["target_3r"]
            
            # Determine partial scale-out / execution blueprint
            if "take-profit" in rec.lower():
                plan_str = f"Take-Profit ({pnl_pct:+.1f}%). Lock in gains now; momentum/target signal active."
            elif "sell" in rec.lower():
                if m.get("has_large_downside_vacuum", False):
                    plan_str = f"Stop breached ({m['atr_stop']}). CRITICAL: {m.get('dist_s', 0):.0f}% room to fall to support ({m['support']}); de-risk/cut loss now."
                elif m.get("near_support_floor", False) and m.get("is_oversold", False):
                    plan_str = f"Stop breached ({m['atr_stop']}). WARNING: Oversold at support ({m['support']}); avoid panic dump. Trim into bounce."
                elif m.get("is_oversold", False):
                    plan_str = f"Stop breached ({m['atr_stop']}). WARNING: RSI oversold ({m.get('rsi', '')}); trim into bounce."
                else:
                    plan_str = f"Exit priority. Violates stop {m['atr_stop']} / trend breakdown."
            elif pnl_pct >= 5.0:
                trim_shares = max(round(sh * 0.30, 3), 0.001) if sh >= 0.1 else sh
                plan_str = f"Runner (+{pnl_pct:.1f}%). Hold toward ${target}; trim 30% ({trim_shares:g} sh) at target."
            elif pnl_pct <= -5.0:
                plan_str = f"Drawdown ({pnl_pct:.1f}%). Hard stop guarded at ${m['atr_stop']}."
            else:
                plan_str = f"Consolidating ({pnl_pct:+.1f}%). Stop defended at ${m['atr_stop']}."
                
            prow = ptable.row()
            pdf.set_fill_color(255, 255, 255) if p_idx % 2 == 0 else pdf.set_fill_color(248, 250, 252)
            pdf.set_font("Helvetica", "", 7)
            pdf.set_text_color(51, 65, 85)
            
            prow.cell(t)
            prow.cell(m["shares_display"])
            prow.cell(f"${float(m['cost_display']):.2f}")
            prow.cell(f"${float(m['latest_price']):.2f}")
            prow.cell(f"${p_val:,.2f}")
            prow.cell(f"{weight:.1f}%")
            
            # PnL Color
            if d_pnl >= 0:
                pdf.set_text_color(21, 128, 61)
                prow.cell(f"+${d_pnl:,.2f} (+{pnl_pct:.1f}%)")
            else:
                pdf.set_text_color(185, 28, 28)
                prow.cell(f"-${abs(d_pnl):,.2f} ({pnl_pct:.1f}%)")
                
            pdf.set_text_color(185, 28, 28)
            prow.cell(f"-${d_risk:,.2f}")
            
            bg_c = (255, 255, 255) if p_idx % 2 == 0 else (248, 250, 252)
            prow.cell(plan_str, style=FontFace(size_pt=6.5, color=(71, 85, 105), fill_color=bg_c))

report_dir = os.path.dirname(os.path.abspath(__file__)) or "."
th_tz = timezone(timedelta(hours=7))
ts_str = datetime.now(th_tz).strftime("%Y%m%d_%H%M%S")
filename = f"us_market_analysis_{ts_str}.pdf"
output_path = os.path.join(report_dir, filename)
try:
    pdf.output(output_path)
    print(f"PDF output finalized successfully as {filename}.")
except PermissionError:
    alt_filename = f"us_market_analysis_{ts_str}_alt.pdf"
    output_path = os.path.join(report_dir, alt_filename)
    pdf.output(output_path)
    print(f"Notice: '{filename}' is open. Saved to '{alt_filename}'.")

# Auto-cleanup: delete US report PDFs older than 2 days (48 hours)
# Parses YYYYMMDD_HHMMSS from filename so it works on GitHub Actions runners (where git checkout resets file mtime)
now_th = datetime.now(th_tz)
retention_cutoff_dt = now_th - timedelta(days=2)
us_report_pattern = re.compile(r"^us_market_analysis(?:_(\d{8}_\d{6})(?:_alt)?|_\d{6})?\.pdf$")
for fname in os.listdir(report_dir):
    m_fn = us_report_pattern.match(fname)
    if m_fn:
        fpath = os.path.join(report_dir, fname)
        if os.path.abspath(fpath) == os.path.abspath(output_path):
            continue
        try:
            if not os.path.isfile(fpath):
                continue
            if m_fn.group(1):
                file_dt = datetime.strptime(m_fn.group(1), "%Y%m%d_%H%M%S").replace(tzinfo=th_tz)
            else:
                file_dt = datetime.fromtimestamp(os.path.getmtime(fpath), tz=th_tz)
            if file_dt < retention_cutoff_dt:
                os.remove(fpath)
                print(f"Auto-deleted old report (>2 days): {fname}")
        except OSError as e:
            print(f"Notice: Could not remove old report '{fname}': {e}")
