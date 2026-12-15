import joblib
import pandas as pd

MODELOS = [
    "modelos/modelo_electrico_RF.pkl",
    "modelos/modelo_randomforest_SDR.pkl"
]
SCALERS = [
    "modelos/scaler_electrico.pkl",
    "modelos/scaler_SDR.pkl"
]

FEATURES = ['f_res_Hz','minS11_dB','VSWR','BW_Hz','ReZ','ImZ','S11_mean_dB','S11_center_dB']
CSV_PATH = "nueva_medicion_alambrica.csv"

# --- Carga ---
dfs = pd.read_csv(CSV_PATH)
X = dfs[FEATURES]

preds_final = []

for m_path, s_path in zip(MODELOS, SCALERS):
    model = joblib.load(m_path)
    scaler = joblib.load(s_path)
    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)
    preds_final.append(preds)

# Promedio o mayoría
import numpy as np
pred_merged = []
for i in range(len(X)):
    vals = [p[i] for p in preds_final]
    val = max(set(vals), key=vals.count)
    pred_merged.append(val)

dfs["Prediccion"] = pred_merged
print("✅ Diagnóstico completado.")
print(dfs[["TipoFalla", "Prediccion"]])

dfs.to_csv("resultado_diagnostico_alambrico.csv", index=False)
