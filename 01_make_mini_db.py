# -*- coding: utf-8 -*-
"""
01_make_mini_db.py
Вырезает последние 200 дней из основной БД и создаёт мини-БД для демо.

Источник:  D:\pyth_projs\shares_helper\crypto_spike.db
Назначение: D:\pyth_projs\shares_helper\demo\mini_spike.db

Таблица ожидается: crypto_prices(coin_id TEXT, timeframe TEXT, ts INTEGER,
                                 open REAL, high REAL, low REAL, close REAL, volume REAL)
"""

import os
import sqlite3
from datetime import datetime

MAIN_DB = r"D:\pyth_projs\shares_helper\crypto_spike.db"
DEMO_DIR = r"D:\pyth_projs\shares_helper\demo"
MINI_DB = os.path.join(DEMO_DIR, "mini_spike.db")
DAYS_BACK = 200  # последние 200 дней

os.makedirs(DEMO_DIR, exist_ok=True)

def main():
    if not os.path.exists(MAIN_DB):
        print(f"⚠️ Не найден исходный файл БД: {MAIN_DB}")
        return

    # подключаемся к исходной БД, находим max(ts) для timeframe='1h'
    src = sqlite3.connect(MAIN_DB)
    cur = src.cursor()
    row = cur.execute("""
        SELECT MAX(ts) FROM crypto_prices WHERE timeframe='1h'
    """).fetchone()
    if not row or row[0] is None:
        print("⚠️ Не удалось найти MAX(ts) в исходной БД.")
        src.close()
        return
    max_ts = int(row[0])
    cut_ts = max_ts - DAYS_BACK * 24 * 3600

    print(f"MAX ts = {max_ts} | cut_ts = {cut_ts} | back={DAYS_BACK}d")

    # создаём/пересоздаём мини-БД
    if os.path.exists(MINI_DB):
        os.remove(MINI_DB)
    dst = sqlite3.connect(MINI_DB)
    dst.execute("PRAGMA journal_mode=WAL;")
    dst.execute("PRAGMA synchronous=OFF;")

    # создаём таблицу
    dst.execute("""
        CREATE TABLE IF NOT EXISTS crypto_prices(
            coin_id TEXT,
            timeframe TEXT,
            ts INTEGER,
            open REAL, high REAL, low REAL, close REAL, volume REAL
        )
    """)

    # переносим данные
    print("Копирую записи за последние 200 дней...")
    # Индекс/батчи не обязательны — SQLite справится, но сделаем вставку батчами
    batch = []
    inserted = 0
    for row in cur.execute("""
        SELECT coin_id, timeframe, ts, open, high, low, close, volume
        FROM crypto_prices
        WHERE timeframe='1h' AND ts>=?
        ORDER BY ts ASC
    """, (cut_ts,)):
        batch.append(row)
        if len(batch) >= 10000:
            dst.executemany("""
                INSERT INTO crypto_prices(coin_id, timeframe, ts, open, high, low, close, volume)
                VALUES(?,?,?,?,?,?,?,?)
            """, batch)
            inserted += len(batch)
            batch.clear()
    if batch:
        dst.executemany("""
            INSERT INTO crypto_prices(coin_id, timeframe, ts, open, high, low, close, volume)
            VALUES(?,?,?,?,?,?,?,?)
        """, batch)
        inserted += len(batch)

    # индексы
    print("Создаю индексы...")
    dst.execute("CREATE INDEX IF NOT EXISTS idx_cp_tf_ts ON crypto_prices(timeframe, ts);")
    dst.execute("CREATE INDEX IF NOT EXISTS idx_cp_coin_tf_ts ON crypto_prices(coin_id, timeframe, ts);")
    dst.commit()
    src.close()
    dst.close()

    print(f"✓ Мини-БД готова: {MINI_DB} | записей скопировано: {inserted}")

if __name__ == "__main__":
    main()
