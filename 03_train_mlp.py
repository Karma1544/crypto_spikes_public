# -*- coding: utf-8 -*-
"""
03_train_mlp.py
Обучение компактной нейросети (sklearn MLPClassifier) на датасете из mini-БД.
Сохранение scaler + модели в demo\models\

Сплит по времени: последние 50 дней → test, остальное → train.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
from sklearn.pipeline import Pipeline

DEMO_DIR = r"D:\pyth_projs\shares_helper\demo"
DATA_CSV = os.path.join(DEMO_DIR, "data", "dataset.csv")
MODEL_DIR = os.path.join(DEMO_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

TEST_DAYS = 50  # последние 50 дней на тест

FEATURES = [
    "ret_1h","ret_4h","ret_24h","vol_24h","vol_ch_24h","bb_pos_24h","rsi14","btc_24h_ret","log_vol","volume"
]
TARGET = "y_spike4"

def to_finite_df(df: pd.DataFrame, feat_cols) -> pd.DataFrame:
    df = df.copy()
    # только нужные столбцы
    keep = ["ts", TARGET] + feat_cols
    df = df[keep]
    # заменяем inf → NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    # выбрасываем строки с NaN в признаках или цели
    df.dropna(subset=feat_cols + [TARGET], inplace=True)
    # фильтрация на конечность
    mask = np.isfinite(df[feat_cols].to_numpy()).all(axis=1)
    df = df.loc[mask].reset_index(drop=True)
    # цель к int {0,1}
    df[TARGET] = df[TARGET].astype(int).clip(0, 1)
    return df

def main():
    if not os.path.exists(DATA_CSV):
        print(f"⚠️ Нет датасета: {DATA_CSV}. Сначала запусти 02_build_dataset_from_db.py")
        return

    df = pd.read_csv(DATA_CSV).sort_values("ts").reset_index(drop=True)
    df = to_finite_df(df, FEATURES)

    if df.empty:
        print("⚠️ После очистки не осталось строк. Проверь 02_build_dataset_from_db.py")
        return

    # разрез по времени
    max_ts = df["ts"].max()
    cut_ts = max_ts - TEST_DAYS*24*3600

    train = df[df["ts"] < cut_ts].copy()
    test  = df[df["ts"] >= cut_ts].copy()

    if len(train) < 200 or len(test) < 50:
        print("ℹ️ Предупреждение: мало данных для надёжной оценки (train<200 или test<50).")

    X_train = train[FEATURES].to_numpy(dtype=float)
    y_train = train[TARGET].to_numpy(dtype=int)

    X_test  = test[FEATURES].to_numpy(dtype=float)
    y_test  = test[TARGET].to_numpy(dtype=int)

    # финальные проверки
    assert np.isfinite(X_train).all(), "X_train содержит не-конечные значения"
    assert np.isfinite(X_test).all(),  "X_test содержит не-конечные значения"

    # простой пайплайн: StandardScaler + MLP
    clf = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=80,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=42,
            verbose=False
        ))
    ])

    clf.fit(X_train, y_train)

    # метрики
    def safem_auc(y, p):
        try:
            return roc_auc_score(y, p)
        except Exception:
            return float("nan")

    def safem_ap(y, p):
        try:
            return average_precision_score(y, p)
        except Exception:
            return float("nan")

    p_tr = clf.predict_proba(X_train)[:,1]
    p_te = clf.predict_proba(X_test)[:,1] if len(X_test) else np.array([])

    print("\n== Train ==")
    print(f"AUC: {safem_auc(y_train, p_tr):.4f}")
    print(f"AP:  {safem_ap(y_train, p_tr):.4f}")
    yhat_tr = (p_tr >= 0.5).astype(int)
    print(f"ACC: {accuracy_score(y_train, yhat_tr):.4f}")

    print("\n== Test ==")
    if len(X_test):
        print(f"AUC: {safem_auc(y_test, p_te):.4f}")
        print(f"AP:  {safem_ap(y_test, p_te):.4f}")
        yhat_te = (p_te >= 0.5).astype(int)
        print(f"ACC: {accuracy_score(y_test, yhat_te):.4f}")
    else:
        print("Нет тестовой выборки.")

    # сохраняем модель
    out_pkl = os.path.join(MODEL_DIR, "mlp_classifier.pkl")
    joblib.dump(clf, out_pkl)
    print(f"\n✓ Сохранено: {out_pkl}")

if __name__ == "__main__":
    main()
