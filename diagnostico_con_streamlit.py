import zmq, joblib, pandas as pd, json, os, csv, time
from datetime import datetime

# =========================
# CONFIGURACIÓN GENERAL
# =========================
ZMQ_PORT = 6000
ZMQ_ADDR = f"tcp://localhost:{ZMQ_PORT}"

BASE_DIR = r"C:\Users\marto\OneDrive\Escritorio\tesis antenas simuladas\tesisentrenamiento\inferencia"
LOG_PATH = os.path.join(BASE_DIR, "diagnostico_log_v2.csv")

LIVE_LOG_EVERY_SEC = 1.0
SWEEP_TIMEOUT_SEC = 12.0
MAX_SWEEP_POINTS = 3000

# =========================
# REGLAS RF
# =========================
N78_MIN_HZ = 3.3e9
N78_MAX_HZ = 3.8e9
MENSAJE_FUERA_N78 = "Antena fuera de la banda 5G n78"

F_START = 3.30e9
F_STOP  = 3.80e9
F_STEP  = 5e6
RESET_TOL = 2 * F_STEP

DELTA_P_TH = 10.0
P_PEAK_MIN = -80.0

F_NOM = 3.50e9
DF_TH = 20e6

# =========================
# MODELOS
# =========================
MODELOS = {
    "inalambrico": {
        "modelo": ["modelos_guardados/modelos inalambricos/modelo_randomforest_wireless.pkl"],
        "scaler": ["modelos_guardados/modelos inalambricos/scaler_wireless.pkl"],
        "features": [
            "freq_peak_Hz",
            "P_peak_dB",
            "P_mean_dB",
            "P_std_dB",
            "BW_Hz",
            "centroid_Hz",
        ],
    }
}

# =========================
# ZMQ
# =========================
ctx = zmq.Context()
socket = ctx.socket(zmq.SUB)
socket.connect(ZMQ_ADDR)
socket.setsockopt_string(zmq.SUBSCRIBE, "")

# =========================
# CSV
# =========================
HEADER = [
    "timestamp", "modo", "modelo_id", "prediccion",
    "center_freq", "f_res_Hz", "df_MHz",
    "freq_peak_Hz",
    "P_mean_dB", "P_peak_dB", "deltaP_dB",
    "P_std_dB", "BW_Hz", "centroid_Hz",
    "minS11_dB", "nvec_accum"
]

os.makedirs(BASE_DIR, exist_ok=True)
if not os.path.exists(LOG_PATH):
    with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(HEADER)

print("🧠 Inferencia iniciada")
print(f"📂 Log: {LOG_PATH}")

# =========================
# HELPERS
# =========================
def safe_float(x):
    try:
        return float(x)
    except:
        return None

def append_row(row):
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)

def sweep_reset(fc, last_fc):
    return last_fc is not None and fc < last_fc - RESET_TOL

def compute_f_res(points):
    if not points:
        return None, None
    best = max(points, key=lambda x: x["P_peak"])
    return best["fc"], best

# =========================
# SWEEP STATE
# =========================
sweep_points = []
last_fc = None
last_live = 0
last_activity = time.time()

# =========================
# LOOP
# =========================
while True:
    try:
        msg = socket.recv_string()
        data = json.loads(msg)
        now = time.time()

        fc = safe_float(data.get("center_freq"))
        Ppk = safe_float(data.get("P_peak_dB"))
        Pm  = safe_float(data.get("P_mean_dB"))
        dP  = safe_float(data.get("deltaP_dB"))
        nacc = data.get("nvec_accum", "")

        if None in (fc, Ppk, Pm, dP):
            continue

        # ---- LIVE LOG ----
        if now - last_live >= LIVE_LOG_EVERY_SEC:
            last_live = now
            append_row([
                datetime.now().isoformat(timespec="seconds"),
                "inalambrico", "inalambrico_M1", "LIVE",
                fc, "", "",
                data.get("freq_peak_Hz", ""),
                Pm, Ppk, dP,
                data.get("P_std_dB", ""),
                data.get("BW_Hz", ""),
                data.get("centroid_Hz", ""),
                data.get("minS11_dB", ""),
                nacc
            ])

        # ---- SWEEP ----
        if dP >= DELTA_P_TH and Ppk > P_PEAK_MIN:
            sweep_points.append({"fc": fc, "P_peak": Ppk, "raw": data})

        end_sweep = sweep_reset(fc, last_fc) or (now - last_activity > SWEEP_TIMEOUT_SEC)
        last_fc = fc
        last_activity = now

        if not end_sweep:
            continue

        f_res, best = compute_f_res(sweep_points)
        sweep_points = []

        ts = datetime.now().isoformat(timespec="seconds")

        if f_res is None:
            append_row([ts,"inalambrico","inalambrico_M1","NoSignal","","","","","","","","","","",""])
            print("⚠️ NoSignal")
            continue

        df_mhz = (f_res - F_NOM)/1e6
        estado = "InBand_OK" if abs(df_mhz) <= DF_TH/1e6 else f"Shifted {df_mhz:+.1f} MHz"

        append_row([
            ts,"inalambrico","inalambrico_M1",estado,
            best["raw"].get("center_freq"), f_res, f"{df_mhz:.1f}",
            best["raw"].get("freq_peak_Hz"),
            best["raw"].get("P_mean_dB"),
            best["raw"].get("P_peak_dB"),
            best["raw"].get("deltaP_dB"),
            best["raw"].get("P_std_dB"),
            best["raw"].get("BW_Hz"),
            best["raw"].get("centroid_Hz"),
            best["raw"].get("minS11_dB"),
            best["raw"].get("nvec_accum","")
        ])

        print(f"✔ Sweep OK | f_res={f_res/1e9:.3f} GHz | {estado}")

    except KeyboardInterrupt:
        break
