# -*- coding: utf-8 -*-
"""
04_evaluate_hard_tp.py (robust, no leakage, exposure-capped)

Изменения:
- Вход в сделку по ОТКРЫТИЮ следующего часа (ts_next = ts + 3600), а не по текущему close.
- Совокупная экспозиция ограничена: в любой момент времени сумма аллокаций открытых позиций
  <= min($1000, 10% текущего equity).
- Позиции живут до выхода (TP/SL/TIME). Equity обновляется только в момент закрытия.
- Не открываем новую позицию по coin, если по нему уже есть открытая.
- Метрики: итоговая доходность портфеля, PF, MDD (по помесячной/почасовой кривой equity).
"""

import os
import sqlite3
import joblib
import numpy as np
import pandas as pd
from collections import deque

DEMO_DIR = r"D:\pyth_projs\shares_helper\demo"
MINI_DB = os.path.join(DEMO_DIR, "mini_spike.db")
DATA_CSV = os.path.join(DEMO_DIR, "data", "dataset.csv")
MODEL_PKL = os.path.join(DEMO_DIR, "models", "mlp_classifier.pkl")
OUT_DIR = os.path.join(DEMO_DIR, "results_min")
os.makedirs(OUT_DIR, exist_ok=True)

# Торговые параметры (жёсткий TP/SL)
P_THRESHOLD = 0.50
TP_ABS = 0.025   # +2.5%
SL_ABS = 0.020   # -2.0%
HOLD_H  = 4
FEE_IN  = 0.001  # 0.10%
FEE_OUT = 0.001  # 0.10%

FEATURES = [
    "ret_1h","ret_4h","ret_24h","vol_24h","vol_ch_24h",
    "bb_pos_24h","rsi14","btc_24h_ret","log_vol","volume"
]

MAX_TRADES_PER_HOUR = 3  # максимум «кандидатов» в час (ещё ограничит экспозиция)

# ---------- helpers ----------

def get_price_at(cur, coin_id: str, ts: int, field: str = "open"):
    row = cur.execute(f"""
        SELECT {field} FROM crypto_prices
        WHERE coin_id=? AND timeframe='1h' AND ts=? LIMIT 1
    """, (coin_id.lower(), int(ts))).fetchone()
    if not row:
        return None
    px = float(row[0])
    return None if not np.isfinite(px) or px <= 0 else px

def get_forward_bars_after(cur, coin_id: str, ts_entry: int, hours: int):
    """
    Возвращает bars строго ПОСЛЕ момента входа ts_entry (т.е. первые бары проверки TP/SL).
    """
    end_ts = int(ts_entry) + hours * 3600
    rows = cur.execute("""
        SELECT ts, open, high, low, close, volume
        FROM crypto_prices
        WHERE coin_id=? AND timeframe='1h' AND ts>? AND ts<=?
        ORDER BY ts ASC
    """, (coin_id.lower(), int(ts_entry), int(end_ts))).fetchall()
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["ts","open","high","low","close","volume"]).astype(float)
    return df

def simulate_trade_with_exit(entry_px, bars, tp_abs, sl_abs, fee_in, fee_out):
    """
    Возвращает: (net_return, exit_mode, exit_hour_index, exit_ts)
    exit_hour_index: 0..H-1 (на каком баре из будущих случился выход) или len(bars)-1 для TIME
    exit_ts: timestamp бара, на котором закрылись (по TP/SL/TIME)
    """
    if bars is None or len(bars) == 0:
        return 0.0, "NO_DATA", 0, None

    tp_price = entry_px * (1.0 + tp_abs)
    sl_price = entry_px * (1.0 - sl_abs)

    for i, r in enumerate(bars.itertuples(index=False)):
        # r: (ts, open, high, low, close, volume)
        if r.high >= tp_price:
            gross = (1.0 + tp_abs)
            net = gross * (1.0 - fee_out) / (1.0 + fee_in) - 1.0
            return float(net), "TP", i, int(r.ts)
        if r.low <= sl_price:
            gross = (1.0 - sl_abs)
            net = gross * (1.0 - fee_out) / (1.0 + fee_in) - 1.0
            return float(net), "SL", i, int(r.ts)

    # TIME exit на последнем баре
    last = bars.iloc[-1]
    gross = float(last["close"]) / float(entry_px)
    net = gross * (1.0 - fee_out) / (1.0 + fee_in) - 1.0
    return float(net), "TIME", len(bars) - 1, int(last["ts"])

def btc_24h_ret(cur, ts):
    rows = cur.execute("""
        SELECT close FROM crypto_prices
        WHERE coin_id='bitcoin' AND timeframe='1h' AND ts IN (?,?)
        ORDER BY ts ASC
    """, (int(ts) - 24*3600, int(ts))).fetchall()
    if len(rows) < 2:
        return np.nan
    a, b = float(rows[0][0]), float(rows[-1][0])
    if a <= 0:
        return np.nan
    return (b / a - 1.0)

def max_drawdown(equity_series):
    e = np.asarray(equity_series, dtype=float)
    if len(e) == 0:
        return 0.0
    peaks = np.maximum.accumulate(e)
    dd = (e / peaks) - 1.0
    return float(np.min(dd) * 100.0)

# ---------- main ----------

def main():
    # базовые проверки
    if not os.path.exists(MINI_DB):
        print(f"⚠️ Нет мини-БД: {MINI_DB}. Сначала 01_make_mini_db.py")
        return
    if not os.path.exists(DATA_CSV):
        print(f"⚠️ Нет датасета: {DATA_CSV}. Сначала 02_build_dataset_from_db.py")
        return
    if not os.path.exists(MODEL_PKL):
        print(f"⚠️ Нет модели: {MODEL_PKL}. Сначала 03_train_mlp.py")
        return

    df_all = pd.read_csv(DATA_CSV).sort_values("ts").reset_index(drop=True)

    # предикт p
    X_clean = df_all[FEATURES].replace([np.inf, -np.inf], np.nan).dropna()
    if X_clean.empty:
        print("⚠️ После очистки нет данных для предикта.")
        return

    idx = X_clean.index
    X = X_clean.to_numpy(dtype=float)
    df = df_all.loc[idx].reset_index(drop=True)

    clf = joblib.load(MODEL_PKL)
    p = clf.predict_proba(X)[:, 1]
    df["p"] = p

    # сигналы
    sig = df[df["p"] >= P_THRESHOLD].copy()
    if sig.empty:
        print("⚠️ Нет сигналов на выбранном пороге P_THRESHOLD.")
        return

    # работаем по времени
    conn = sqlite3.connect(MINI_DB)
    cur = conn.cursor()

    # состояние портфеля
    equity0 = 10000.0
    equity = float(equity0)
    equity_curve = []  # помесячный/почасовой срез equity для MDD
    trades_closed = []
    open_positions = {}  # coin -> dict(position)

    # подготовим список уникальных часов (по сигналам), отсортированный
    hours = np.array(sorted(sig["ts"].unique()), dtype=int)

    # будем идти по каждому часу, закрывая те, у кого exit_ts == текущему часу,
    # затем открывая новые (с ограничением экспозиции)
    # также заполняем equity_curve «по часу» для адекватного MDD
    for ts in hours:
        # 1) Сначала закрываем позиции, у которых настал час выхода
        coins_to_close = []
        for coin, pos in open_positions.items():
            if pos["exit_ts"] is not None and pos["exit_ts"] <= ts:
                # закрываем: прибавляем pnl
                equity += pos["pnl"]
                trades_closed.append({
                    "ts_entry": pos["ts_entry"],
                    "ts_exit": pos["exit_ts"],
                    "coin": coin,
                    "p": pos["p"],
                    "ret_net": pos["ret_net"],
                    "pnl": pos["pnl"],
                    "alloc": pos["alloc"],
                    "mode": pos["mode"],
                    "btc_24h": btc_24h_ret(cur, pos["ts_entry"])
                })
                coins_to_close.append(coin)
        for coin in coins_to_close:
            open_positions.pop(coin, None)

        # 2) Новые входы по сигналам этого часа, НО вход происходит на следующем часе open
        chunk = sig[sig["ts"] == ts].sort_values("p", ascending=False).head(MAX_TRADES_PER_HOUR)
        if not chunk.empty:
            # доступный бюджет экспозиции на этот момент
            budget_cap = min(1000.0, equity * 0.1)
            used = sum(pos["alloc"] for pos in open_positions.values())
            avail = max(0.0, budget_cap - used)

            # оставляем только те сигналы, где по монете нет открытой позиции
            chunk = chunk[~chunk["coin_id"].str.lower().isin(open_positions.keys())]
            if not chunk.empty and avail > 0:
                # равномерно делим доступный бюджет между кандидатами
                n_new = len(chunk)
                alloc_per_trade = avail / n_new

                for _, r in chunk.iterrows():
                    coin = r["coin_id"].lower()
                    # предполагаем вход на следующей свече по open:
                    ts_entry = int(ts) + 3600
                    entry_px = get_price_at(cur, coin, ts_entry, field="open")
                    if entry_px is None:
                        continue

                    # симуляция наперёд от момента входа
                    bars = get_forward_bars_after(cur, coin, ts_entry, HOLD_H)
                    ret_net, mode, exit_h, exit_ts = simulate_trade_with_exit(
                        entry_px, bars, TP_ABS, SL_ABS, FEE_IN, FEE_OUT
                    )
                    if exit_ts is None:
                        # нет данных — пропускаем
                        continue

                    alloc = float(alloc_per_trade)
                    pnl = alloc * ret_net

                    # открываем позицию: она «занимает» экспозицию alloc до exit_ts
                    open_positions[coin] = {
                        "coin": coin,
                        "p": float(r["p"]),
                        "ts_entry": ts_entry,
                        "entry_px": float(entry_px),
                        "ret_net": float(ret_net),
                        "pnl": float(pnl),
                        "alloc": alloc,
                        "mode": mode,
                        "exit_h": int(exit_h),
                        "exit_ts": int(exit_ts)
                    }

        # equity-кривая «по часу» — без MTM, просто держим текущий уровень
        equity_curve.append(equity)

    # После последнего часа — закрываем всё, что ещё открыто (если хотим финализировать период)
    # Здесь принимаем TIME по последнему известному close (консервативно: пропускаем, если нет баров).
    if open_positions:
        for coin, pos in list(open_positions.items()):
            # если позиция ещё «в будущем», просто считаем, что она не успела закрыться в периоде
            # и НЕ учитываем её (консервативно). Или можно принудительно TIME по последнему доступному close,
            # тогда нужен ещё один запрос, но для минимальной версии оставим как есть.
            # В академическом отчёте лучше явно указать, что позиции, не закрывшиеся до конца окна, не учитывались.
            pass

    # метрики
    if not trades_closed:
        print("⚠️ Не было закрытых сделок в рассматриваемом окне.")
        return

    td = pd.DataFrame(trades_closed).sort_values("ts_exit").reset_index(drop=True)

    wr = (td["ret_net"] > 0).mean() * 100.0
    avg = td["ret_net"].mean() * 100.0
    med = td["ret_net"].median() * 100.0
    tp_rate = (td["mode"]=="TP").mean() * 100.0
    sl_rate = (td["mode"]=="SL").mean() * 100.0
    tm_rate = (td["mode"]=="TIME").mean() * 100.0

    total_pnl = float(td["pnl"].sum())
    ret_total_pct = (equity / equity0 - 1.0) * 100.0
    gross_pos = td.loc[td["pnl"] > 0, "pnl"].sum()
    gross_neg = -td.loc[td["pnl"] < 0, "pnl"].sum()
    pf = (gross_pos / gross_neg) if gross_neg > 0 else np.inf
    mdd = max_drawdown(equity_curve)

    print("\n========================")
    print("   EVALUATION (HARD TP)")
    print("========================")
    print(f"Сделок: {len(td)}")
    print(f"Win rate: {wr:.1f}%")
    print(f"Avg return (net per trade): {avg:.2f}% | Median: {med:.2f}%")
    print(f"TP: {tp_rate:.1f}% | SL: {sl_rate:.1f}% | TIME: {tm_rate:.1f}%")
    print(f"Profit Factor: {pf:.2f}")
    print(f"Итоговая доходность портфеля: {ret_total_pct:+.2f}%")
    print(f"Суммарный PnL: ${total_pnl:,.2f}")
    print(f"Макс. просадка (по equity): {mdd:.2f}%")
    print(f"Итоговый equity: ${equity:,.2f}")

    # сохранения
    os.makedirs(OUT_DIR, exist_ok=True)
    td.to_csv(os.path.join(OUT_DIR, "trades_min.csv"), index=False)
    pd.Series(equity_curve, name="equity").to_csv(os.path.join(OUT_DIR, "equity_curve_min.csv"), index=False)
    print(f"\n✓ Сохранено: {OUT_DIR}\\trades_min.csv, {OUT_DIR}\\equity_curve_min.csv")

if __name__ == "__main__":
    main()
