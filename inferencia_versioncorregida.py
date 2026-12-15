import zmq, joblib, pandas as pd, json, os, csv
from datetime import datetime

# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================
ZMQ_PORT = 6000
ZMQ_ADDR = f"tcp://localhost:{ZMQ_PORT}"
LOG_PATH = "diagnostico_log.csv"

# ============================================================
# FASE 2 — REGLAS FÍSICAS (WIRELESS)
# ============================================================
NOISE_TH_dB = -80.0          # Umbral de ruido (AJUSTABLE)
N78_MIN_HZ = 3.3e9
N78_MAX_HZ = 3.8e9

# ============================================================
# MODELOS (FASE 3+)
# ============================================================
MODELOS = {
    "electrico": {
        "modelo": [
            "modelos_guardados/modelos alambricos/modelo_randomforest_SDR.pkl",
            "modelos_guardados/modelos alambricos/modelo_randomforest_espectral.pkl",
        ],
        "scaler": [
            "modelos_guardados/modelos alambricos/scaler_SDR.pkl",
            "modelos_guardados/modelos alambricos/scaler_espectral.pkl",
        ],
        "features": [
            "f_res_Hz",
            "minS11_dB",
            "VSWR",
            "BW_Hz",
            "S11_mean_dB",
            "S11_center_dB",
        ],
    },
    "inalambrico": {
        "modelo": [
            "modelos_guardados/modelos inalambricos/modelo_randomforest_wireless.pkl",
        ],
        "scaler": [
            "modelos_guardados/modelos inalambricos/scaler_wireless.pkl",
        ],
        "features": [
            "freq_peak_Hz",
            "P_peak_dB",
            "P_mean_dB",
            "P_std_dB",
            "BW_Hz",
            "centroid_Hz",
        ],
    },
}

# ============================================================
# ZMQ SUB
# ============================================================
ctx = zmq.Context()
socket = ctx.socket(zmq.SUB)
socket.connect(ZMQ_ADDR)
socket.setsockopt_string(zmq.SUBSCRIBE, "")

# ============================================================
# CSV LOG
# ============================================================
HEADER = [
    "timestamp", "modo", "modelo_id", "prediccion",
    "freq_peak_Hz", "P_mean_dB", "P_peak_dB",
    "P_std_dB", "BW_Hz", "centroid_Hz", "minS11_dB"
]

if not os.path.exists(LOG_PATH):
    with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(HEADER)

print(f"🧠 Inferencia iniciada | {ZMQ_ADDR}")
print(f"📂 Log: {LOG_PATH}\n")

# ============================================================
# UTILIDADES
# ============================================================
def safe_float(x):
    try:
        return float(x)
    except:
        return None


def safe_get(df, col):
    return df[col].iloc[0] if col in df.columns else None


def append_log_row(row):
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


def detectar_tipo(df):
    if "mode_hint" in df.columns:
        hint = str(df["mode_hint"].iloc[0]).lower()
        if "wire" in hint or "inal" in hint:
            return "inalambrico"
        if "elect" in hint or "alam" in hint:
            return "electrico"
    return None


def cargar_modelos():
    cargados = {}
    for modo, info in MODELOS.items():
        cargados[modo] = []
        for mpath, spath in zip(info["modelo"], info["scaler"]):
            if os.path.exists(mpath) and os.path.exists(spath):
                cargados[modo].append((joblib.load(mpath), joblib.load(spath)))
    return cargados


def inferir_con_modelos(tipo, df):
    resultados = []
    if tipo not in modelos:
        return resultados

    feats = MODELOS[tipo]["features"]
    feats = [f for f in feats if f in df.columns]
    if not feats:
        return resultados

    X = df[feats].values

    for i, (modelo, scaler) in enumerate(modelos[tipo]):
        Xs = scaler.transform(X)
        pred = modelo.predict(Xs)[0]
        resultados.append((f"{tipo}_ML{i+1}", pred))

    return resultados


# ============================================================
# CARGA DE MODELOS
# ============================================================
modelos = cargar_modelos()

# ============================================================
# BUCLE PRINCIPAL
# ============================================================
while True:
    try:
        msg = socket.recv_string()
        data = json.loads(msg)
        df = pd.DataFrame([data])

        tipo = detectar_tipo(df)
        if tipo != "inalambrico":
            continue   # este script se centra en wireless

        # ----------------------------------------------------
        # EXTRAER FEATURES
        # ----------------------------------------------------
        freq_peak = safe_float(safe_get(df, "freq_peak_Hz"))
        P_mean    = safe_float(safe_get(df, "P_mean_dB"))
        P_peak    = safe_float(safe_get(df, "P_peak_dB"))
        P_std     = safe_float(safe_get(df, "P_std_dB"))
        BW        = safe_float(safe_get(df, "BW_Hz"))
        centroid  = safe_float(safe_get(df, "centroid_Hz"))
        minS11    = safe_float(safe_get(df, "minS11_dB"))

        ts = datetime.now().isoformat(timespec="seconds")

        # ====================================================
        # FASE 2.1 — ¿HAY SEÑAL?
        # ====================================================
        if P_mean is None or P_mean < NOISE_TH_dB:
            pred = "NO_SIGNAL"
            modelo_id = "RULE_NO_SIGNAL"

        # ====================================================
        # FASE 2.2 — ¿EN BANDA n78?
        # ====================================================
        elif freq_peak is None or not (N78_MIN_HZ <= freq_peak <= N78_MAX_HZ):
            pred = "FUERA_BANDA"
            modelo_id = "RULE_FUERA_BANDA"

        # ====================================================
        # FASE 3 — ML (SOLO DATOS VÁLIDOS)
        # ====================================================
        else:
            resultados = inferir_con_modelos("inalambrico", df)
            if resultados:
                modelo_id, pred = resultados[0]
            else:
                modelo_id = "RULE_IN_BAND"
                pred = "IN_BAND_OK"

        # ----------------------------------------------------
        # LOG Y SALIDA
        # ----------------------------------------------------
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {modelo_id} → {pred}")

        append_log_row([
            ts, "inalambrico", modelo_id, pred,
            freq_peak, P_mean, P_peak, P_std, BW, centroid, minS11
        ])

    except KeyboardInterrupt:
        print("\n🛑 Inferencia detenida")
        break
    except Exception as e:
        print("⚠️ Error:", e)
