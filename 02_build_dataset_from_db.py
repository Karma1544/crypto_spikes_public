# -*- coding: utf-8 -*-
"""
02_build_dataset_from_db.py
Строит набор фич и меток из мини-БД:
- фичи: моментумы/волатильности/RSI/позиция Боллинджера и т.п. по окнам 4h/24h (только прошлое).
- метка (y): "спайк за 4 часа" — достигнут ли +4% от текущего close по high в следующие 4 часа.

Выход:
  D:\pyth_projs\shares_helper\demo\data\dataset.csv
"""

import os
import sqlite3
import numpy as np
import pandas as pd

DEMO_DIR = r"D:\pyth_projs\shares_helper\demo"
MINI_DB = os.path.join(DEMO_DIR, "mini_spike.db")
OUT_DIR = os.path.join(DEMO_DIR, "data")
os.makedirs(OUT_DIR, exist_ok=True)

# --- параметры фичей/метки
H_FWD = 4               # горизонт "спайка"
SPIKE_THR = 0.04        # 4% вверх по high от текущего close
RSI_PERIOD = 14
EPS = 1e-12

def rsi_from_series(closes: pd.Series, period=14) -> pd.Series:
    delta = closes.diff()
    up = delta.clip(lower=0)
    dn = -delta.clip(upper=0)
    roll_up = up.ewm(alpha=1/period, adjust=False).mean()
    roll_dn = dn.ewm(alpha=1/period, adjust=False).mean()
    rs = roll_up / (roll_dn + EPS)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def safe_pct_change(series: pd.Series, periods: int) -> pd.Series:
    prev = series.shift(periods)
    # избегаем деления на 0 и отрицательных/некорректных значений
    out = np.where(prev > 0, series / prev - 1.0, np.nan)
    return pd.Series(out, index=series.index, dtype=float)

def fetch_coin_df(cur, coin_id: str) -> pd.DataFrame:
    rows = cur.execute("""
        SELECT ts, open, high, low, close, volume
        FROM crypto_prices
        WHERE coin_id=? AND timeframe='1h'
        ORDER BY ts ASC
    """, (coin_id.lower(),)).fetchall()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["ts","open","high","low","close","volume"]).astype(float)
    df["coin_id"] = coin_id.lower()
    return df[["coin_id","ts","open","high","low","close","volume"]]

def list_coins(cur) -> list:
    rows = cur.execute("""
        SELECT DISTINCT coin_id FROM crypto_prices WHERE timeframe='1h'
    """).fetchall()
    return [r[0] for r in rows if r and r[0]]

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    На вход: df одной монеты (coin_id, ts, open, high, low, close, volume)
    Возвращает строки, где фичи (используют только прошлое) и можно посчитать будущую метку.
    """
    df = df.sort_values("ts").reset_index(drop=True)

    # безопасные ретёрны
    df["ret_1h"]   = safe_pct_change(df["close"], 1)
    df["ret_4h"]   = safe_pct_change(df["close"], 4)
    df["ret_24h"]  = safe_pct_change(df["close"], 24)

    # волатильность (стд отклонение 24h) по ret_1h
    df["vol_24h"]  = df["ret_1h"].rolling(24, min_periods=24).std()

    # объёмы: лог-скейл + относительная динамика 24h
    df["volume_pos"] = df["volume"].clip(lower=0) + EPS
    df["log_vol"]    = np.log(df["volume_pos"])
    df["vol_ch_24h"] = safe_pct_change(df["volume_pos"], 24)

    # наличие нулевой дисперсии у close → sd -> 0, даёт бесконечность в bb_pos
    ma24 = df["close"].rolling(24, min_periods=24).mean()
    sd24 = df["close"].rolling(24, min_periods=24).std()
    sd24 = sd24.replace(0, np.nan)  # защищаем деление
    df["bb_pos_24h"] = (df["close"] - ma24) / (sd24)

    # RSI
    df["rsi14"] = rsi_from_series(df["close"], period=RSI_PERIOD)

    # плейсхолдер под btc ретёрн
    df["btc_24h_ret"] = np.nan

    # чистим стартовые NaN
    df = df.dropna(subset=[
        "ret_1h","ret_4h","ret_24h","vol_24h","vol_ch_24h","bb_pos_24h","rsi14","log_vol"
    ]).reset_index(drop=True)

    # каппинг экстремумов (winsorize) — снижает влияние выбросов/шума
    df["ret_1h"]  = df["ret_1h"].clip(-1.0, 1.0)
    df["ret_4h"]  = df["ret_4h"].clip(-1.5, 1.5)
    df["ret_24h"] = df["ret_24h"].clip(-3.0, 3.0)
    df["vol_24h"] = df["vol_24h"].clip(0.0, 0.5)
    df["vol_ch_24h"] = df["vol_ch_24h"].clip(-3.0, 3.0)
    df["bb_pos_24h"] = df["bb_pos_24h"].clip(-5.0, 5.0)
    df["rsi14"] = df["rsi14"].clip(0.0, 100.0)
    # log_vol не клиппим агрессивно — он уже стабилен

    return df

def label_spike(cur, coin: str, ts: int, close_now: float) -> int:
    """
    Метка: в следующие H_FWD часов high достигает >= close_now*(1+SPIKE_THR)
    """
    end_ts = int(ts) + H_FWD * 3600
    rows = cur.execute("""
        SELECT high FROM crypto_prices
        WHERE coin_id=? AND timeframe='1h' AND ts>? AND ts<=?
        ORDER BY ts ASC
    """, (coin.lower(), int(ts), end_ts)).fetchall()
    if not rows:
        return 0
    highs = np.array([float(x[0]) for x in rows], dtype=float)
    return int(np.nanmax(highs) >= close_now * (1.0 + SPIKE_THR))

def btc_24h_ret(cur, ts: int) -> float:
    rows = cur.execute("""
        SELECT close FROM crypto_prices
        WHERE coin_id='bitcoin' AND timeframe='1h' AND ts IN (?,?)
        ORDER BY ts ASC
    """, (int(ts) - 24*3600, int(ts))).fetchall()
    if len(rows) < 2:
        return np.nan
    a, b = float(rows[0][0]), float(rows[-1][0])
    return (b / max(a, EPS) - 1.0)

def sanitize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    # заменим inf/-inf -> NaN, затем дропнем
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    # убедимся, что все признаки конечны
    feat_cols = [
        "ret_1h","ret_4h","ret_24h","vol_24h","vol_ch_24h","bb_pos_24h","rsi14","btc_24h_ret","log_vol","volume"
    ]
    for c in feat_cols:
        if c in df.columns:
            mask = np.isfinite(df[c].values)
            df = df.loc[mask]
    return df.reset_index(drop=True)

def main():
    if not os.path.exists(MINI_DB):
        print(f"⚠️ Не найдена мини-БД: {MINI_DB}. Сначала запусти 01_make_mini_db.py")
        return

    conn = sqlite3.connect(MINI_DB)
    cur = conn.cursor()
    coins = list_coins(cur)
    if not coins:
        print("⚠️ В БД нет монет.")
        conn.close()
        return

    all_rows = []
    for coin in coins:
        df = fetch_coin_df(cur, coin)
        if df.empty:
            continue
        df = build_features(df)
        if df.empty:
            continue

        # дополним btc_24h_ret и метку y (спайк на 4ч)
        btc_rets = []
        labels = []
        for _, r in df.iterrows():
            ts = int(r["ts"])
            btc_rets.append(btc_24h_ret(cur, ts))
            labels.append(label_spike(cur, coin, ts, float(r["close"])))
        df["btc_24h_ret"] = pd.Series(btc_rets, index=df.index).clip(-0.5, 0.5)  # каппинг
        df["y_spike4"] = labels

        all_rows.append(df)

    conn.close()

    if not all_rows:
        print("⚠️ Не удалось собрать ни одной строки датасета.")
        return

    data = pd.concat(all_rows, axis=0, ignore_index=True)

    # оставим только нужные столбцы
    cols = [
        "coin_id","ts","open","high","low","close","volume",
        "ret_1h","ret_4h","ret_24h","vol_24h","vol_ch_24h","bb_pos_24h","rsi14","btc_24h_ret","log_vol",
        "y_spike4"
    ]
    data = data[cols]

    # финальная санитизация
    data = sanitize_dataset(data)

    out_csv = os.path.join(OUT_DIR, "dataset.csv")
    data.to_csv(out_csv, index=False)
    print(f"✓ Сохранено: {out_csv} | rows={len(data)} | coins={len(coins)}")

if __name__ == "__main__":
    main()
