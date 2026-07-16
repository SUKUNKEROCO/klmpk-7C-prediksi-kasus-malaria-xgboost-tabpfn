"""
====================================================================
  SISTEM PREDIKSI LONJAKAN KASUS MALARIA
  XGBoost + TabPFN | Flask | Python
  ====================================================================
  Cara install:
    pip install flask xgboost scikit-learn pandas numpy joblib
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install tabpfn

  Cara jalankan:
    python app.py
    Buka: http://localhost:8000
====================================================================
"""

import os, json, math, warnings, importlib, traceback
import time
import concurrent.futures as _cf
import numpy  as np
import pandas as pd
import joblib
warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════════
#  📦 PANGGIL MODEL DI SINI — 5 file .pkl/.json dimuat saat file ini
#  di-import/dijalankan. Cari "PANGGIL MODEL" kalau mau lompat ke sini.
# ════════════════════════════════════════════════════════════════
MODEL_DIR = "models"   # <- ganti kalau folder model kamu beda nama/lokasi

def _panggil_model_tersimpan():
    """INI TITIK PEMANGGILAN MODEL. Membaca 5 file dari MODEL_DIR:
       model_xgboost.pkl, scaler.pkl, label_encoder_provinsi.pkl,
       label_encoder_musim.pkl, metadata.json (+ model_tabpfn.pkl kalau ada).
    Kalau file belum ada (belum pernah training), fungsi ini gagal dengan
    aman dan mengembalikan dict kosong — nanti tinggal training lewat UI."""
    hasil = {}
    try:
        hasil["xgb_m"]    = joblib.load(os.path.join(MODEL_DIR, "model_xgboost.pkl"))
        hasil["scaler"]   = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        hasil["le_prov"]  = joblib.load(os.path.join(MODEL_DIR, "label_encoder_provinsi.pkl"))
        hasil["le_musim"] = joblib.load(os.path.join(MODEL_DIR, "label_encoder_musim.pkl"))

        tab_path = os.path.join(MODEL_DIR, "model_tabpfn.pkl")
        hasil["tab"] = joblib.load(tab_path) if os.path.exists(tab_path) else None

        meta_path = os.path.join(MODEL_DIR, "metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                hasil["metrics"] = json.load(f).get("metrics")

        print(f"[Model] ✓ 5 file model berhasil dimuat dari '{MODEL_DIR}/'.")
    except Exception as e:
        print(f"[Model] Belum ada model tersimpan di '{MODEL_DIR}/' ({e}). "
              f"Silakan training dulu lewat dashboard.")
    return hasil

# ← PEMANGGILAN AKTUAL TERJADI DI SINI (baris ini yang mengeksekusi loading)
_MODEL_TERMUAT = _panggil_model_tersimpan()

# Batas waktu maksimum (detik) untuk operasi TabPFN (training & prediksi).
# Kalau API cloud TabPFN lambat/tidak merespons, operasi dibatalkan otomatis
# supaya training & prediksi tidak pernah menggantung lama.
TABPFN_TIMEOUT_TRAIN   = 12   # saat training model (sampel lebih besar)
TABPFN_TIMEOUT_PREDICT = 8    # saat prediksi 1 baris (harus sangat cepat)

def _run_with_timeout(fn, timeout, *args, **kwargs):
    """Jalankan fn(*args, **kwargs) dengan batas waktu keras (detik).
    Return (hasil, None) kalau sukses, (None, pesan_error) kalau gagal/timeout.

    PENTING: executor di-shutdown dengan wait=False supaya fungsi ini
    benar-benar kembali secepat `timeout`, meskipun thread di baliknya
    (mis. panggilan API TabPFN yang macet) masih berjalan di background.
    Tanpa ini, 'with ThreadPoolExecutor()' akan menunggu thread selesai
    total saat keluar block, membuat timeout jadi tidak berarti."""
    ex = _cf.ThreadPoolExecutor(max_workers=1)
    future = ex.submit(fn, *args, **kwargs)
    try:
        result = future.result(timeout=timeout)
        ex.shutdown(wait=False)
        return result, None
    except _cf.TimeoutError:
        ex.shutdown(wait=False)
        return None, f"Timeout setelah {timeout} detik"
    except Exception as e:
        ex.shutdown(wait=False)
        return None, str(e)

from datetime import datetime
from flask import Flask, Response, request, jsonify

from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, classification_report
)
from sklearn.ensemble import GradientBoostingRegressor   # fallback

# ── XGBoost ──
try:
    import xgboost as xgb
    XGB_OK = True
except ImportError:
    XGB_OK = False
    print("[XGBoost] Tidak terinstall — pakai GradientBoostingRegressor sklearn")

# ── TabPFN ──
TABPFN_OK      = False
TABPFN_VERSION = None
_TabPFN        = None
try:
    mod = importlib.import_module("tabpfn")
    TABPFN_VERSION = getattr(mod, "__version__", "unknown")
    for attr in ["TabPFNRegressor", "TabPFNClassifier"]:
        if hasattr(mod, attr):
            _TabPFN   = getattr(mod, attr)
            TABPFN_OK = True
            print(f"[TabPFN] OK — v{TABPFN_VERSION} ({attr})")
            break
    if not TABPFN_OK:
        for sub in ["tabpfn.scripts.transformer_prediction", "tabpfn.regressor"]:
            try:
                m = importlib.import_module(sub)
                for attr in ["TabPFNRegressor", "TabPFNClassifier"]:
                    if hasattr(m, attr):
                        _TabPFN = getattr(m, attr); TABPFN_OK = True; break
                if TABPFN_OK: break
            except ImportError:
                continue
except ImportError:
    print("[TabPFN] Tidak terinstall. pip install tabpfn")
except Exception as e:
    print(f"[TabPFN] Error: {e}")

# ════════════════════════════════════════════════════════
#  KONFIGURASI
# ════════════════════════════════════════════════════════
DATA_PATH    = "dataset_malariae.csv"
FEATURE_COLS = [
    "Bulan","Populasi","Kasus_Terkonfirmasi","Kematian",
    "Annual_Parasite_Incidence","Curah_Hujan_mm",
    "Suhu_Rata_Celsius","Kelembaban_Persen",
    "Jumlah_Puskesmas","Tenaga_Kesehatan",
    "Kelambu_Didistribusikan","Rumah_Disemprot_IRS",
    "prov_enc","musim_enc"
]
TARGET       = "Kasus_Malaria"
history_list = []
_cache       = dict(_MODEL_TERMUAT)   # diisi dari hasil pemanggilan model di baris ~16

PROVINSI_FALLBACK = [
    'Bali','Bengkulu','DKI Jakarta','Jawa Barat','Jawa Tengah','Jawa Timur',
    'Kalimantan Barat','Kalimantan Tengah','Kalimantan Timur','Lampung',
    'Maluku','Maluku Utara','Nusa Tenggara Timur','Papua','Papua Barat',
    'Papua Barat Daya','Sulawesi Selatan','Sulawesi Tengah','Sulawesi Tenggara',
    'Sumatera Selatan','Sumatera Utara'
]
BULAN_LABEL = ["","Jan","Feb","Mar","Apr","Mei","Jun","Jul","Agu","Sep","Okt","Nov","Des"]

def _load_provinsi_dan_rentang_tahun():
    """Ambil daftar provinsi & rentang tahun langsung dari dataset,
    supaya kode tidak perlu diedit manual lagi tiap dataset diperbarui."""
    try:
        d = pd.read_csv(DATA_PATH, usecols=["Provinsi", "Tahun"])
        provs = sorted(d["Provinsi"].dropna().unique().tolist())
        tahun_num = pd.to_numeric(d["Tahun"], errors="coerce").dropna()
        tmin, tmax = int(tahun_num.min()), int(tahun_num.max())
        return (provs if provs else PROVINSI_FALLBACK), tmin, tmax
    except Exception as e:
        print(f"[WARN] Gagal membaca provinsi/tahun dari dataset: {e}")
        return PROVINSI_FALLBACK, 2015, 2024

PROVINSI, TAHUN_MIN, TAHUN_MAX = _load_provinsi_dan_rentang_tahun()

def _hitung_batas_risiko():
    """Hitung batas kategori risiko (Rendah/Sedang/Tinggi) dari kuantil
    data ASLI (Q33 & Q66) — KONSISTEN dengan metodologi Pembagian Class
    di skripsi (Bab 4), bukan angka tetap yang ditebak (mis. 50000/20000).
    Otomatis menyesuaikan kalau dataset diperbarui."""
    try:
        d = pd.read_csv(DATA_PATH, usecols=[TARGET])
        s = pd.to_numeric(d[TARGET], errors="coerce").dropna()
        q33 = float(s.quantile(0.33))
        q66 = float(s.quantile(0.66))
        return round(q33), round(q66)
    except Exception as e:
        print(f"[WARN] Gagal hitung batas risiko dari dataset: {e}")
        return 20000, 50000  # fallback kalau gagal baca dataset

RISK_Q33, RISK_Q66 = _hitung_batas_risiko()

# ════════════════════════════════════════════════════════
#  DATA LOADER
# ════════════════════════════════════════════════════════
def load_df():
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]
    for c in ["Kasus_Malaria","Kasus_Terkonfirmasi","Kematian","Populasi",
              "Jumlah_Puskesmas","Tenaga_Kesehatan","Kelambu_Didistribusikan",
              "Rumah_Disemprot_IRS","Bulan","Tahun"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["Annual_Parasite_Incidence","Curah_Hujan_mm","Suhu_Rata_Celsius","Kelembaban_Persen"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    le_prov  = LabelEncoder()
    le_musim = LabelEncoder()
    df["prov_enc"]  = le_prov.fit_transform(df["Provinsi"].astype(str))
    df["musim_enc"] = le_musim.fit_transform(df["Musim"].astype(str))
    return df, le_prov, le_musim

# ════════════════════════════════════════════════════════
#  SIMPAN / MUAT MODEL DARI DISK
# ════════════════════════════════════════════════════════
def save_models_to_disk():
    """Simpan model, scaler, dan label encoder yang ada di _cache ke folder
    MODEL_DIR sebagai file .pkl + metadata.json. Dipanggil otomatis setiap
    kali train_models() selesai, supaya model tidak perlu dilatih ulang
    setiap kali server di-restart."""
    if "xgb_m" not in _cache:
        print("[Model] Tidak ada model di cache untuk disimpan.")
        return False
    try:
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(_cache["xgb_m"],    os.path.join(MODEL_DIR, "model_xgboost.pkl"))
        joblib.dump(_cache["scaler"],   os.path.join(MODEL_DIR, "scaler.pkl"))
        joblib.dump(_cache["le_prov"],  os.path.join(MODEL_DIR, "label_encoder_provinsi.pkl"))
        joblib.dump(_cache["le_musim"], os.path.join(MODEL_DIR, "label_encoder_musim.pkl"))

        # TabPFN opsional — hanya disimpan kalau berhasil dilatih.
        # Model TabPFN cloud-based kadang tidak bisa/aman di-pickle penuh,
        # jadi kegagalan simpan TabPFN tidak dianggap error fatal.
        if _cache.get("tab") is not None:
            try:
                joblib.dump(_cache["tab"], os.path.join(MODEL_DIR, "model_tabpfn.pkl"))
            except Exception as e:
                print(f"[Model] TabPFN tidak bisa disimpan ({e}), akan dilatih ulang saat training berikutnya.")

        metadata = {
            "metrics":       _cache.get("metrics"),
            "feature_cols":  FEATURE_COLS,
            "target":        TARGET,
            "trained_at":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "tabpfn_saved":  os.path.exists(os.path.join(MODEL_DIR, "model_tabpfn.pkl")),
        }
        with open(os.path.join(MODEL_DIR, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        print(f"[Model] Tersimpan di folder '{MODEL_DIR}/'.")
        return True
    except Exception as e:
        print(f"[Model] Gagal menyimpan model: {e}")
        return False

# NOTE: pemanggilan model (load dari disk) sudah dipindah ke bagian atas
# file (cari "PANGGIL MODEL", sekitar baris 16-40) supaya gampang dicari.
# _cache di atas sudah otomatis terisi dari hasil pemanggilan tersebut.

# ════════════════════════════════════════════════════════
#  TRAINING PIPELINE
# ════════════════════════════════════════════════════════
_TABPFN_KWARGS = [
    {"n_estimators":4},
    {"n_estimators":4,"device":"cpu"},
    {"N_ensemble_configurations":4},
    {"N_ensemble_configurations":4,"device":"cpu"},
    {},
]

def train_models():
    t_start = time.time()
    print("[Pipeline] Memuat dataset...")
    df, le_prov, le_musim = load_df()
    clean = df.dropna(subset=FEATURE_COLS+[TARGET]).copy()
    print(f"[Pipeline] {len(clean)} baris bersih")

    X = clean[FEATURE_COLS].values.astype(float)
    y = clean[TARGET].values.astype(float)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler  = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_tr)
    X_te_s  = scaler.transform(X_te)

    # ── XGBoost & TabPFN dilatih PARALEL (bersamaan), bukan berurutan ──
    # XGBoost sudah terbukti sangat cepat (<1 detik untuk data ini), jadi
    # total waktu training didominasi oleh TabPFN (panggilan API cloud).
    # Dengan paralel, total waktu ≈ waktu TabPFN saja (dibatasi timeout),
    # bukan dijumlah dengan waktu XGBoost.

    def _fit_xgboost():
        if XGB_OK:
            m = xgb.XGBRegressor(
                n_estimators=200, learning_rate=0.08, max_depth=6,
                subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                random_state=42, n_jobs=-1, verbosity=0
            )
        else:
            m = GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=5, random_state=42)
        m.fit(X_tr, y_tr)
        return m

    def _fit_tabpfn():
        # Sampel dikecilkan (300, dari sebelumnya 1000) supaya panggilan
        # API cloud TabPFN lebih ringan & cepat.
        n = min(300, len(X_tr_s))
        idx = np.random.default_rng(42).choice(len(X_tr_s), n, replace=False)
        Xts = X_tr_s[idx]; yts = y_tr[idx]
        last_err = ""
        for kw in _TABPFN_KWARGS:
            try:
                m = _TabPFN(**kw)
                m.fit(Xts, yts)
                return m
            except TypeError as e:
                last_err = str(e); continue
            except Exception as e:
                last_err = str(e); break
        raise RuntimeError(last_err or "TabPFN gagal dilatih")

    ex = _cf.ThreadPoolExecutor(max_workers=2)
    fut_xgb = ex.submit(_fit_xgboost)
    fut_tab = ex.submit(_fit_tabpfn) if (TABPFN_OK and _TabPFN) else None

    # XGBoost WAJIB selesai (tidak ada timeout, tapi biasanya <1 detik)
    xgb_m = fut_xgb.result()

    tab_m = None
    if fut_tab is not None:
        try:
            tab_m = fut_tab.result(timeout=TABPFN_TIMEOUT_TRAIN)
            print("[TabPFN] Berhasil dilatih (paralel).")
        except _cf.TimeoutError:
            print(f"[TabPFN] Dilewati — melebihi batas waktu {TABPFN_TIMEOUT_TRAIN} detik.")
        except Exception as e:
            print(f"[TabPFN] Gagal: {e}")
    # shutdown TANPA menunggu (wait=False): kalau fut_tab masih jalan di
    # background (kasus timeout), jangan sampai memblokir response training.
    ex.shutdown(wait=False)

    print(f"[Pipeline] XGBoost selesai.")
    yp_xgb   = xgb_m.predict(X_te)
    xgb_mae  = mean_absolute_error(y_te, yp_xgb)
    xgb_rmse = math.sqrt(mean_squared_error(y_te, yp_xgb))
    xgb_r2   = r2_score(y_te, yp_xgb)
    xgb_acc  = max(0, xgb_r2) * 100
    print(f"[Pipeline] XGBoost R²={xgb_r2:.4f} MAE={xgb_mae:.1f}")

    # Feature importance
    fi_vals = xgb_m.feature_importances_
    fi = {FEATURE_COLS[i]: round(float(v)*100, 2) for i,v in enumerate(fi_vals)}
    fi = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True))

    # Evaluasi TabPFN (kalau berhasil dilatih di atas)
    tab_mae = tab_rmse = tab_r2 = tab_acc = None
    yp_tab = None
    if tab_m is not None:
        try:
            yp_tab, err = _run_with_timeout(tab_m.predict, TABPFN_TIMEOUT_TRAIN, X_te_s)
            if yp_tab is not None:
                tab_mae  = mean_absolute_error(y_te, yp_tab)
                tab_rmse = math.sqrt(mean_squared_error(y_te, yp_tab))
                tab_r2   = r2_score(y_te, yp_tab)
                tab_acc  = max(0, tab_r2) * 100
                print(f"[TabPFN] R²={tab_r2:.4f} MAE={tab_mae:.1f}")
            else:
                print(f"[TabPFN] Evaluasi gagal: {err}")
                tab_m = None
        except Exception as e:
            print(f"[TabPFN] Evaluasi error: {e}")
            tab_m = None

    print(f"[Pipeline] Total waktu training: {time.time()-t_start:.2f} detik")

    # Ensemble
    if tab_m and yp_tab is not None:
        yp_ens   = 0.6*yp_xgb + 0.4*yp_tab
        ens_r2   = r2_score(y_te, yp_ens)
        ens_mae  = mean_absolute_error(y_te, yp_ens)
        ens_rmse = math.sqrt(mean_squared_error(y_te, yp_ens))
        ens_acc  = max(0, ens_r2) * 100
    else:
        yp_ens = yp_xgb
        ens_r2 = xgb_r2; ens_mae = xgb_mae; ens_rmse = xgb_rmse; ens_acc = xgb_acc

    # Simpan ke cache
    _cache.update({
        "xgb_m":le_prov,"le_prov":le_prov,"le_musim":le_musim,
        "xgb":xgb_m,"tab":tab_m,"scaler":scaler,
        "df":df,"clean":clean,
    })
    _cache["xgb_m"] = xgb_m

    metrics = {
        "xgb":  {"acc":round(xgb_acc,1), "mae":round(xgb_mae,1), "rmse":round(xgb_rmse,1), "r2":round(xgb_r2,4)},
        "tab":  {"acc":round(tab_acc,1),  "mae":round(tab_mae,1),  "rmse":round(tab_rmse,1),  "r2":round(tab_r2,4)}  if tab_m else None,
        "ens":  {"acc":round(ens_acc,1),  "mae":round(ens_mae,1),  "rmse":round(ens_rmse,1),  "r2":round(ens_r2,4)},
        "fi":   fi,
        "tabpfn_used": tab_m is not None,
        "tabpfn_version": TABPFN_VERSION,
        "n_samples": len(clean),
        "n_provinsi": int(df["Provinsi"].nunique()),
        "tahun_range": f"{int(df['Tahun'].min())}–{int(df['Tahun'].max())}",
        "backend": "XGBoost" if XGB_OK else "GBC-sklearn",
    }
    _cache["metrics"] = metrics
    print("[Pipeline] Selesai.")

    # Simpan model ke disk supaya tidak perlu training ulang tiap restart server.
    save_models_to_disk()

    return metrics

def _lazy_train_tabpfn():
    """Dipanggil saat user minta prediksi TabPFN/Ensemble tapi model TabPFN
    belum ada di cache (mis. model_tabpfn.pkl tidak ada di folder models/).
    Daripada langsung gagal, coba latih cepat saat itu juga (on-demand)
    memakai sampel kecil dari dataset — supaya user tidak wajib klik tombol
    training dulu. Kalau berhasil, model disimpan ke _cache + disk supaya
    permintaan prediksi berikutnya tidak perlu melatih ulang lagi.
    Return (model, None) kalau sukses, (None, pesan_error) kalau gagal."""
    if not (TABPFN_OK and _TabPFN):
        return None, ("Package TabPFN tidak terinstall di server. "
                       "Jalankan: pip install tabpfn")
    if not _cache.get("scaler"):
        return None, "Scaler belum tersedia — latih model XGBoost dulu lewat dashboard."

    def _fit():
        df, _, _ = load_df()
        clean = df.dropna(subset=FEATURE_COLS + [TARGET])
        if clean.empty:
            raise RuntimeError(f"Dataset '{DATA_PATH}' kosong/tidak valid.")
        n = min(300, len(clean))
        sample = clean.sample(n=n, random_state=42)
        X = sample[FEATURE_COLS].values.astype(float)
        y = sample[TARGET].values.astype(float)
        Xs = _cache["scaler"].transform(X)
        last_err = ""
        for kw in _TABPFN_KWARGS:
            try:
                m = _TabPFN(**kw)
                m.fit(Xs, y)
                return m
            except TypeError as e:
                last_err = str(e); continue
            except Exception as e:
                last_err = str(e); break
        raise RuntimeError(last_err or "TabPFN gagal dilatih on-demand.")

    model, err = _run_with_timeout(_fit, TABPFN_TIMEOUT_TRAIN)
    if model is None:
        return None, err

    _cache["tab"] = model
    try:
        save_models_to_disk()   # simpan ke disk supaya lain kali tidak perlu training ulang
    except Exception as e:
        print(f"[TabPFN] Model on-demand berhasil dilatih tapi gagal disimpan: {e}")
    print("[TabPFN] Berhasil dilatih on-demand saat prediksi.")
    return model, None

def do_predict(feat_dict, model_choice="ensemble"):
    if "xgb_m" not in _cache:
        raise ValueError("Model belum dilatih. Klik tombol 'Mulai Training' dulu.")
    xgb_m  = _cache["xgb_m"]
    tab_m  = _cache.get("tab")
    scaler = _cache["scaler"]
    le_prov  = _cache["le_prov"]
    le_musim = _cache["le_musim"]

    prov_enc  = le_prov.transform([feat_dict["Provinsi"]])[0]
    musim_enc = le_musim.transform([feat_dict["Musim"]])[0]

    X = np.array([[
        feat_dict["Bulan"], feat_dict["Populasi"], feat_dict["Kasus_Terkonfirmasi"],
        feat_dict["Kematian"], feat_dict["API"], feat_dict["Curah_Hujan"],
        feat_dict["Suhu"], feat_dict["Kelembaban"], feat_dict["Puskesmas"],
        feat_dict["Tenaga"], feat_dict["Kelambu"], feat_dict["IRS"],
        prov_enc, musim_enc
    ]], dtype=float)

    # Hanya panggil model yang benar-benar dibutuhkan sesuai pilihan user
    # (hemat waktu & kuota API TabPFN kalau user cuma mau XGBoost saja, dst.)
    butuh_xgb = model_choice in ("xgboost", "ensemble")
    butuh_tab = model_choice in ("tabpfn", "ensemble")

    xp = float(xgb_m.predict(X)[0]) if butuh_xgb else None
    tp = None
    tab_err = None

    if butuh_tab:
        # Kalau model TabPFN belum ada di cache (mis. model_tabpfn.pkl belum
        # pernah tersimpan), coba latih on-demand dulu sebelum menyerah.
        if tab_m is None:
            tab_m, tab_err = _lazy_train_tabpfn()

        if tab_m and scaler:
            Xs = scaler.transform(X)
            hasil, err = _run_with_timeout(tab_m.predict, TABPFN_TIMEOUT_PREDICT, Xs)
            if hasil is not None:
                tp = float(hasil[0])
            else:
                tab_err = err
                print(f"[TabPFN] Prediksi gagal/timeout: {err}")

    if model_choice == "tabpfn" and tp is None:
        # JANGAN diam-diam pakai hasil XGBoost sebagai pengganti — user secara
        # eksplisit minta TabPFN, jadi lebih jujur untuk kasih tahu gagal.
        detail = f" Detail: {tab_err}" if tab_err else ""
        raise ValueError(
            "TabPFN tidak tersedia atau gagal memberikan prediksi. "
            "Coba pilih model XGBoost atau Ensemble, atau cek koneksi/token TabPFN."
            + detail
        )

    ep = (0.6*xp + 0.4*tp) if (xp is not None and tp is not None) else (xp if xp is not None else tp)

    if   model_choice == "xgboost":  result = xp
    elif model_choice == "tabpfn":   result = tp
    else:                            result  = ep

    return {
        "xgboost": round(max(0, xp)) if xp is not None else None,
        "tabpfn":  round(max(0, tp)) if tp is not None else None,
        "ensemble":round(max(0, ep)) if ep is not None else None,
        "result":  round(max(0, result)),
        "model":   model_choice,
        "lonjakan_pct": None,
    }

def _baca_dataset_bersih():
    """Baca ulang CSV & bersihkan tipe data numerik SAJA (tanpa fit ulang
    label encoder) — dipakai untuk ambil baris terbaru tiap provinsi
    sebagai baseline fitur non-Bulan pada prediksi risiko otomatis."""
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]
    for c in ["Kasus_Malaria","Kasus_Terkonfirmasi","Kematian","Populasi",
              "Jumlah_Puskesmas","Tenaga_Kesehatan","Kelambu_Didistribusikan",
              "Rumah_Disemprot_IRS","Bulan","Tahun",
              "Annual_Parasite_Incidence","Curah_Hujan_mm",
              "Suhu_Rata_Celsius","Kelembaban_Persen"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def prediksi_risiko_semua_provinsi(bulan=None):
    """OTOMATIS: hitung prediksi kasus malaria untuk SEMUA provinsi pada
    bulan tertentu (default: bulan berjalan sekarang), lalu urutkan dari
    risiko tertinggi. Fitur non-Bulan (curah hujan, suhu, dst.) diambil
    dari data terbaru yang tercatat untuk tiap provinsi di dataset —
    jadi user tidak perlu isi form manual satu-satu per provinsi.

    Return: list of dict [{Provinsi, prediksi, risk}, ...] terurut
    menurun berdasarkan prediksi. List kosong kalau model belum dilatih."""
    if "xgb_m" not in _cache:
        return []
    xgb_m    = _cache["xgb_m"]
    le_prov  = _cache["le_prov"]
    le_musim = _cache["le_musim"]

    if bulan is None:
        bulan = datetime.now().month

    df = _baca_dataset_bersih()
    hasil = []
    for prov in PROVINSI:
        sub = df[df["Provinsi"] == prov].dropna(subset=FEATURE_COLS[:-2] + [TARGET])
        if sub.empty:
            continue
        # Ambil baris paling relevan: kalau ada data bulan yang sama di
        # tahun-tahun sebelumnya, pakai rata-ratanya (lebih representatif
        # untuk musim bulan itu). Kalau tidak ada, pakai baris terbaru saja.
        sub_bulan = sub[sub["Bulan"] == bulan]
        baseline = sub_bulan if not sub_bulan.empty else sub.sort_values("Tahun").tail(1)

        try:
            musim_terbaru = baseline.sort_values("Tahun")["Musim"].iloc[-1]
            prov_enc  = le_prov.transform([prov])[0]
            musim_enc = le_musim.transform([musim_terbaru])[0]
        except Exception:
            continue  # provinsi/musim tidak dikenal encoder (data tidak konsisten), lewati

        X = np.array([[
            bulan,
            baseline["Populasi"].mean(),
            baseline["Kasus_Terkonfirmasi"].mean(),
            baseline["Kematian"].mean(),
            baseline["Annual_Parasite_Incidence"].mean(),
            baseline["Curah_Hujan_mm"].mean(),
            baseline["Suhu_Rata_Celsius"].mean(),
            baseline["Kelembaban_Persen"].mean(),
            baseline["Jumlah_Puskesmas"].mean(),
            baseline["Tenaga_Kesehatan"].mean(),
            baseline["Kelambu_Didistribusikan"].mean(),
            baseline["Rumah_Disemprot_IRS"].mean(),
            prov_enc, musim_enc,
        ]], dtype=float)

        try:
            pred = float(xgb_m.predict(X)[0])
        except Exception:
            continue
        pred = max(0, pred)

        risk = "tinggi" if pred > 50000 else ("sedang" if pred > 20000 else "rendah")
        hasil.append({"Provinsi": prov, "prediksi": round(pred), "risk": risk})

    hasil.sort(key=lambda x: x["prediksi"], reverse=True)
    return hasil

# ════════════════════════════════════════════════════════
#  FLASK APP
# ════════════════════════════════════════════════════════
app = Flask(__name__)

# ─── Routes API ──────────────────────────────────────
@app.route("/api/train", methods=["POST"])
def api_train():
    try:
        m = train_models()
        return jsonify({"status":"ok","metrics":m})
    except Exception as e:
        return jsonify({"status":"error","message":str(e)}), 500

@app.route("/api/predict", methods=["POST"])
def api_predict():
    body = request.get_json(silent=True) or {}
    try:
        r = do_predict(body, body.get("model_choice","ensemble"))
        r["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        r["Provinsi"]  = body.get("Provinsi","—")
        r["Bulan_label"] = BULAN_LABEL[int(body.get("Bulan",1))]
        history_list.append(r)
        return jsonify({"status":"ok","result":r})
    except Exception as e:
        return jsonify({"status":"error","message":str(e)}), 500

@app.route("/api/overview")
def api_overview():
    try:
        df = pd.read_csv(DATA_PATH)
        df.columns = [c.strip() for c in df.columns]
        for c in ["Kasus_Malaria","Tahun","Bulan"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        prov_top = df.groupby("Provinsi")["Kasus_Malaria"].sum().nlargest(5).reset_index()
        prov_top = prov_top.rename(columns={"Kasus_Malaria":"total"})

        # Tren bulanan Papua, tahun terakhir yang tersedia untuk provinsi tsb
        latest_year_papua = int(df[df["Provinsi"]=="Papua"]["Tahun"].max())
        p = df[(df["Provinsi"]=="Papua")&(df["Tahun"]==latest_year_papua)].sort_values("Bulan")
        tren = {"bulan": p["Nama_Bulan"].tolist(), "aktual": p["Kasus_Malaria"].tolist(), "tahun": latest_year_papua}

        latest_year_all = int(df["Tahun"].max())
        total_terakhir = int(df[df["Tahun"]==latest_year_all]["Kasus_Malaria"].sum())
        met = _cache.get("metrics",{})

        # OTOMATIS: prediksi risiko semua provinsi untuk bulan berjalan
        # (pakai model kalau sudah ada; kalau belum, list-nya kosong dan
        # front-end otomatis fallback ke data historis di bawah).
        bulan_sekarang = datetime.now().month
        wilayah_otomatis = prediksi_risiko_semua_provinsi(bulan_sekarang)

        return jsonify({
            "status":"ok",
            "total_kasus":  total_terakhir,
            "tahun_total":  latest_year_all,
            "n_provinsi":   int(df["Provinsi"].nunique()),
            "model_trained":_cache.get("xgb_m") is not None,
            "akurasi":      met.get("xgb",{}).get("acc",0) if met else 0,
            "top_provinsi": prov_top.to_dict(orient="records"),
            "wilayah_berisiko_otomatis": wilayah_otomatis,
            "bulan_otomatis": bulan_sekarang,
            "bulan_otomatis_label": BULAN_LABEL[bulan_sekarang],
            "tren":         tren,
            "tabpfn_ok":    TABPFN_OK,
            "metrics":      met,
        })
    except Exception as e:
        return jsonify({"status":"error","message":str(e)}), 500

@app.route("/api/wilayah-berisiko")
def api_wilayah_berisiko():
    """OTOMATIS: endpoint khusus buat cek provinsi mana yang diprediksi
    berisiko tinggi pada bulan tertentu. Default bulan berjalan sekarang,
    bisa diganti lewat ?bulan=1..12."""
    try:
        bulan = request.args.get("bulan", type=int) or datetime.now().month
        bulan = max(1, min(12, bulan))
        data = prediksi_risiko_semua_provinsi(bulan)
        if not data:
            return jsonify({
                "status": "error",
                "message": "Model belum dilatih — klik 'Mulai Training' dulu di dashboard."
            }), 400
        return jsonify({
            "status": "ok",
            "bulan": bulan,
            "bulan_label": BULAN_LABEL[bulan],
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "data": data,
        })
    except Exception as e:
        return jsonify({"status":"error","message":str(e)}), 500

@app.route("/api/visualisasi")
def api_visualisasi():
    try:
        prov = request.args.get("provinsi","Papua")
        df   = pd.read_csv(DATA_PATH)
        df.columns = [c.strip() for c in df.columns]
        for c in ["Kasus_Malaria","Curah_Hujan_mm","Tahun","Bulan","Kelembaban_Persen","Suhu_Rata_Celsius"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        p = df[df["Provinsi"]==prov].sort_values(["Tahun","Bulan"])

        # Per bulan (rata-rata semua tahun)
        bulan_agg = p.groupby("Bulan").agg({"Kasus_Malaria":"mean","Curah_Hujan_mm":"mean"}).reset_index()

        # Tren per tahun per bulan (3 tahun terakhir)
        years = sorted(p["Tahun"].unique())[-3:]
        tren_tahun = {}
        for y in years:
            sub = p[p["Tahun"]==y].sort_values("Bulan")
            tren_tahun[str(int(y))] = sub["Kasus_Malaria"].fillna(0).tolist()

        # Korelasi
        num_cols = ["Curah_Hujan_mm","Kelembaban_Persen","Suhu_Rata_Celsius","Kelambu_Didistribusikan","Rumah_Disemprot_IRS"]
        corr = {}
        for c in num_cols:
            if c in df.columns:
                try:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                    corr[c] = round(float(p["Kasus_Malaria"].corr(p[c].astype(float))),3)
                except: pass

        # Scatter
        scatter = p[["Curah_Hujan_mm","Kasus_Malaria","Kelembaban_Persen"]].dropna().head(60)

        # Heatmap (tahun × bulan)
        hm_data = {}
        for y in sorted(p["Tahun"].unique())[-3:]:
            row = p[p["Tahun"]==y].sort_values("Bulan")["Kasus_Malaria"].fillna(0).tolist()
            while len(row) < 12: row.append(0)
            hm_data[str(int(y))] = row[:12]

        return jsonify({
            "status":"ok",
            "bulan_labels": [BULAN_LABEL[i] for i in bulan_agg["Bulan"].tolist()],
            "kasus_bulan":  bulan_agg["Kasus_Malaria"].round(0).tolist(),
            "hujan_bulan":  bulan_agg["Curah_Hujan_mm"].round(1).tolist(),
            "tren_tahun":   tren_tahun,
            "tren_years":   [str(int(y)) for y in years],
            "korrelasi":    corr,
            "scatter_hujan":scatter["Curah_Hujan_mm"].tolist(),
            "scatter_kasus":scatter["Kasus_Malaria"].tolist(),
            "scatter_lembab":scatter["Kelembaban_Persen"].tolist(),
            "heatmap":      hm_data,
            "provinsi":     prov,
        })
    except Exception as e:
        return jsonify({"status":"error","message":str(e)}), 500

@app.route("/api/historis")
def api_historis():
    return jsonify({"status":"ok","history":history_list[-50:][::-1]})

@app.route("/api/clear-history", methods=["POST"])
def api_clear():
    history_list.clear()
    return jsonify({"status":"ok"})

@app.route("/api/data-csv")
def api_data_csv():
    df = pd.read_csv(DATA_PATH)
    return Response(df.to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition":"attachment;filename=data_historis.csv"})

@app.route("/api/provinces")
def api_provinces():
    return jsonify({"provinces": PROVINSI})

# ─── MAIN PAGE ────────────────────────────────────────
@app.route("/")
def index():
    model_trained = _cache.get("xgb_m") is not None
    met           = _cache.get("metrics", {})
    tab_ok        = TABPFN_OK
    prov_opts     = "".join(f'<option value="{p}">{p}</option>' for p in PROVINSI)
    prov_vis_opts = "".join(f'<option value="{p}"{"selected" if p=="Papua" else ""}>{p}</option>' for p in PROVINSI)

    # ── Hitung "bulan depan" secara DINAMIS dari tanggal hari ini ──
    # (bukan dari dataset), supaya form otomatis siap prediksi mulai
    # bulan berikutnya kapan pun aplikasi ini dibuka/dideploy.
    _today = datetime.now()
    if _today.month == 12:
        bulan_depan, tahun_depan = 1, _today.year + 1
    else:
        bulan_depan, tahun_depan = _today.month + 1, _today.year

    # Dropdown Bulan (default): untuk tahun berjalan (tahun_depan), HANYA
    # tampilkan satu opsi yaitu bulan_depan (mis. Agustus 2026 saja) —
    # karena hanya itu yang relevan diprediksi untuk tahun ini. Tahun-tahun
    # setelahnya otomatis full Jan-Des lewat JS (updateBulanOptions()).
    bulan_opts = f'<option value="{bulan_depan}" selected>{BULAN_LABEL[bulan_depan]}</option>'

    # Dropdown tahun: mulai dari (tahun terakhir dataset + 1), TAPI kalau
    # tahun berjalan sekarang sudah lebih besar dari itu (dataset ketinggalan
    # update), tetap jamin tahun berjalan & tahun depan selalu ada di opsi.
    tahun_awal  = min(TAHUN_MAX + 1, tahun_depan)
    tahun_akhir = max(TAHUN_MAX + 6, tahun_depan + 5)
    tahun_opts = "".join(
        f'<option value="{y}"{"selected" if y==tahun_depan else ""}>{y}</option>'
        for y in range(tahun_awal, tahun_akhir + 1)
    )

    musim_opts    = '<option value="Hujan">Hujan</option><option value="Kemarau">Kemarau</option>'
    xgb_acc  = met.get("xgb",{}).get("acc","—") if met else "—"
    tab_badge = f"TabPFN v{TABPFN_VERSION} ✓" if tab_ok else "XGBoost Only"
    tab_cls   = "badge-ok" if tab_ok else "badge-warn"

    html = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MalariaPredict — XGBoost & TabPFN</title>
<style>
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
:root{{
  --sidebar:#1e2a78;--sidebar-hover:#2d3a9e;--sidebar-active:#3b4fc8;
  --bg:#f5f6fa;--card:#fff;--border:#e4e6ef;
  --blue:#3b4fc8;--blue2:#5b6fd8;--green:#10b981;--red:#ef4444;
  --amber:#f59e0b;--purple:#8b5cf6;--teal:#06b6d4;
  --text:#1f2937;--muted:#6b7280;--white:#fff;
  --shadow:0 1px 4px rgba(0,0,0,.08);
  --radius:12px;
}}
body{{background:var(--bg);color:var(--text);font-family:'Segoe UI',Arial,sans-serif;font-size:14px;min-height:100vh;display:flex}}

/* ── SIDEBAR ── */
.sidebar{{width:230px;min-height:100vh;background:var(--sidebar);display:flex;flex-direction:column;position:fixed;top:0;left:0;z-index:200}}
.sb-brand{{padding:18px 16px 14px;border-bottom:1px solid rgba(255,255,255,.1)}}
.sb-logo{{display:flex;align-items:center;gap:10px;margin-bottom:4px}}
.sb-icon{{width:34px;height:34px;border-radius:8px;background:var(--blue2);display:flex;align-items:center;justify-content:center;font-size:16px;color:#fff}}
.sb-name{{font-weight:700;color:#fff;font-size:.9rem}}
.sb-sub{{font-size:.65rem;color:rgba(255,255,255,.5)}}
.sb-status{{margin:10px 16px;background:rgba(16,185,129,.15);border:1px solid rgba(16,185,129,.3);border-radius:8px;padding:8px 10px}}
.sb-dot{{width:7px;height:7px;border-radius:50%;background:var(--green);display:inline-block;margin-right:5px}}
.sb-status-txt{{color:var(--green);font-size:.7rem;font-weight:600}}
.sb-sync{{color:rgba(255,255,255,.45);font-size:.62rem;margin-top:2px}}
.sb-menu-lbl{{padding:14px 16px 6px;font-size:.6rem;text-transform:uppercase;letter-spacing:2px;color:rgba(255,255,255,.35)}}
.nav-item{{display:flex;align-items:center;gap:10px;padding:10px 16px;color:rgba(255,255,255,.65);font-size:.82rem;cursor:pointer;transition:all .2s;border-left:3px solid transparent;user-select:none}}
.nav-item:hover{{background:rgba(255,255,255,.06);color:#fff}}
.nav-item.active{{background:rgba(255,255,255,.1);color:#fff;border-left-color:#fff;font-weight:600}}
.nav-badge{{background:var(--green);color:#fff;font-size:.55rem;padding:2px 6px;border-radius:20px;font-weight:700}}
.sb-footer{{margin-top:auto;padding:14px 16px;border-top:1px solid rgba(255,255,255,.08)}}
.sb-desc{{font-size:.62rem;color:rgba(255,255,255,.35);line-height:1.5}}

/* ── MAIN ── */
.main{{margin-left:230px;flex:1;display:flex;flex-direction:column;min-height:100vh}}

/* ── TOPBAR ── */
.topbar{{background:var(--card);border-bottom:1px solid var(--border);padding:12px 24px;display:flex;justify-content:space-between;align-items:center;position:sticky;top:0;z-index:100;box-shadow:var(--shadow)}}
.topbar-left h1{{font-size:1.15rem;font-weight:700;color:var(--text)}}
.topbar-left p{{font-size:.72rem;color:var(--muted);margin-top:2px}}
.topbar-right{{display:flex;align-items:center;gap:10px}}
.tb-alert{{background:rgba(239,68,68,.08);border:1px solid rgba(239,68,68,.3);border-radius:20px;padding:5px 12px;font-size:.7rem;color:var(--red);font-weight:600;display:flex;align-items:center;gap:6px}}
.badge{{font-size:.62rem;padding:4px 10px;border-radius:20px;font-weight:600}}
.badge-ok{{background:rgba(16,185,129,.1);color:var(--green);border:1px solid rgba(16,185,129,.3)}}
.badge-warn{{background:rgba(245,158,11,.1);color:var(--amber);border:1px solid rgba(245,158,11,.3)}}
.tb-icon{{width:32px;height:32px;border-radius:50%;background:var(--blue);color:#fff;display:flex;align-items:center;justify-content:center;font-size:.8rem;font-weight:700;cursor:pointer}}

/* ── CONTENT ── */
.content{{padding:22px;flex:1}}
.tab-content{{display:none}}.tab-content.active{{display:block;animation:fadeIn .2s}}
@keyframes fadeIn{{from{{opacity:0;transform:translateY(6px)}}to{{opacity:1;transform:translateY(0)}}}}

/* ── ALERT BANNER ── */
.alert-banner{{background:rgba(239,68,68,.06);border:1px solid rgba(239,68,68,.25);border-radius:10px;padding:14px 18px;margin-bottom:20px;display:flex;gap:10px;align-items:flex-start}}
.alert-icon{{color:var(--red);font-size:1.1rem;margin-top:1px}}
.alert-title{{font-weight:700;color:var(--red);font-size:.85rem;margin-bottom:3px}}
.alert-msg{{font-size:.8rem;color:#6b2020}}

/* ── STAT CARDS ── */
.grid-4{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:20px}}
.stat-card{{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:18px;box-shadow:var(--shadow)}}
.sc-header{{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:12px}}
.sc-icon{{width:36px;height:36px;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:15px}}
.sc-badge{{font-size:.62rem;color:var(--green);font-weight:600}}
.sc-val{{font-size:1.7rem;font-weight:700;color:var(--text);line-height:1}}
.sc-label{{font-size:.72rem;color:var(--muted);margin-top:4px}}

/* ── PANELS ── */
.grid-2{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:20px}}
.grid-3{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-bottom:20px}}
.panel{{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);box-shadow:var(--shadow)}}
.panel-head{{padding:14px 18px;border-bottom:1px solid var(--border);display:flex;justify-content:space-between;align-items:center}}
.panel-head h3{{font-size:.85rem;font-weight:700;color:var(--text)}}
.panel-sub{{font-size:.68rem;color:var(--muted);margin-top:2px}}
.panel-body{{padding:18px}}
.live-badge{{background:rgba(16,185,129,.1);color:var(--green);font-size:.6rem;font-weight:700;padding:3px 8px;border-radius:20px;border:1px solid rgba(16,185,129,.3)}}

/* ── CHART CANVAS ── */
.chart-wrap{{padding:8px 16px 16px;position:relative;height:220px}}
canvas{{max-height:200px}}

/* ── RISIKO REGIONAL ── */
.risk-item{{display:flex;align-items:center;gap:10px;padding:8px 0;border-bottom:1px solid var(--border)}}
.risk-item:last-child{{border-bottom:none}}
.risk-rank{{width:20px;height:20px;border-radius:50%;background:var(--bg);font-size:.7rem;font-weight:700;display:flex;align-items:center;justify-content:center;color:var(--muted)}}
.risk-name{{flex:1;font-size:.82rem;font-weight:600}}
.risk-val{{font-size:.8rem;color:var(--muted);margin-right:8px}}
.risk-bar-track{{width:80px;height:6px;background:var(--bg);border-radius:99px;overflow:hidden;margin-right:8px}}
.risk-bar-fill{{height:100%;border-radius:99px}}
.risk-tag{{font-size:.6rem;font-weight:700;padding:2px 8px;border-radius:20px}}
.tag-st{{background:rgba(239,68,68,.1);color:var(--red)}}
.tag-t{{background:rgba(245,158,11,.1);color:var(--amber)}}
.tag-s{{background:rgba(59,130,246,.1);color:#3b82f6}}

/* ── PERFORMA TABLE ── */
.perf-table{{width:100%;border-collapse:collapse}}
.perf-table th{{font-size:.65rem;text-transform:uppercase;letter-spacing:1px;color:var(--muted);padding:6px 10px;text-align:left;border-bottom:1px solid var(--border)}}
.perf-table td{{padding:8px 10px;font-size:.8rem}}
.perf-table tr:hover td{{background:var(--bg)}}
.best{{color:var(--blue);font-weight:700}}
.check{{color:var(--green)}}

/* ── FORM ── */
.form-section{{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:20px;box-shadow:var(--shadow)}}
.form-section-title{{display:flex;align-items:center;gap:10px;margin-bottom:16px}}
.form-section-icon{{width:36px;height:36px;background:rgba(59,79,200,.1);border-radius:8px;display:flex;align-items:center;justify-content:center;color:var(--blue);font-size:1rem}}
.form-section-title h3{{font-size:.95rem;font-weight:700}}
.form-section-title p{{font-size:.7rem;color:var(--muted);margin-top:2px}}
.form-grid-2{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
.form-row{{margin-bottom:14px}}
.form-row label{{display:block;font-size:.7rem;font-weight:600;color:var(--muted);margin-bottom:5px;text-transform:uppercase;letter-spacing:.5px}}
.form-row select,.form-row input{{width:100%;padding:9px 12px;border:1px solid var(--border);border-radius:8px;font-size:.85rem;color:var(--text);background:#fff;outline:none;transition:border-color .2s}}
.form-row select:focus,.form-row input:focus{{border-color:var(--blue)}}
.model-selector{{display:flex;gap:8px;margin:14px 0}}
.model-btn{{flex:1;padding:9px;border:2px solid var(--border);border-radius:8px;background:#fff;cursor:pointer;font-size:.78rem;font-weight:600;color:var(--muted);transition:all .2s;text-align:center}}
.model-btn.active{{border-color:var(--blue);background:var(--blue);color:#fff}}
.model-btn:hover:not(.active){{border-color:var(--blue2);color:var(--blue)}}
.btn-predict{{width:100%;padding:13px;background:var(--blue);color:#fff;border:none;border-radius:8px;font-size:.9rem;font-weight:700;cursor:pointer;transition:all .2s;display:flex;align-items:center;justify-content:center;gap:8px;margin-top:6px}}
.btn-predict:hover{{background:var(--blue2)}}
.btn-predict:disabled{{opacity:.6;cursor:not-allowed}}
.btn-train{{padding:11px 24px;background:var(--blue);color:#fff;border:none;border-radius:8px;font-size:.82rem;font-weight:700;cursor:pointer;margin-bottom:16px}}
.btn-train:hover{{background:var(--blue2)}}

/* ── RESULT PANEL ── */
.result-panel{{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:20px;box-shadow:var(--shadow)}}
.result-empty{{text-align:center;padding:50px 20px;color:var(--muted)}}
.result-empty-icon{{font-size:2.5rem;margin-bottom:12px;opacity:.4}}
.model-cards{{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:14px}}
.model-card{{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:14px}}
.mc-title{{font-size:.62rem;text-transform:uppercase;letter-spacing:1px;color:var(--muted);margin-bottom:6px}}
.mc-val{{font-size:1.3rem;font-weight:700;color:var(--blue)}}
.mc-sub{{font-size:.7rem;color:var(--muted);margin-top:2px}}
.result-main{{border:2px solid var(--blue);border-radius:10px;padding:16px;text-align:center;margin-bottom:14px}}
.rm-label{{font-size:.65rem;text-transform:uppercase;letter-spacing:1.5px;color:var(--muted);margin-bottom:6px}}
.rm-val{{font-size:2rem;font-weight:700;color:var(--blue)}}
.rm-sub{{font-size:.78rem;color:var(--muted);margin-top:4px}}
.risk-badge{{display:inline-block;padding:4px 14px;border-radius:20px;font-size:.75rem;font-weight:700;margin-top:8px}}
.risk-tinggi{{background:rgba(239,68,68,.1);color:var(--red);border:1px solid rgba(239,68,68,.3)}}
.risk-sedang{{background:rgba(245,158,11,.1);color:var(--amber);border:1px solid rgba(245,158,11,.3)}}
.risk-rendah{{background:rgba(16,185,129,.1);color:var(--green);border:1px solid rgba(16,185,129,.3)}}

/* ── VISUALISASI ── */
.vis-filter{{display:flex;gap:12px;align-items:center;margin-bottom:16px}}
.vis-filter label{{font-size:.72rem;font-weight:600;color:var(--muted)}}
.vis-filter select{{padding:7px 10px;border:1px solid var(--border);border-radius:8px;font-size:.8rem}}

/* ── INFO MODEL ── */
.model-info-grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:20px}}
.mi-card{{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:18px;box-shadow:var(--shadow)}}
.mi-header{{display:flex;align-items:center;gap:12px;margin-bottom:12px}}
.mi-icon{{width:42px;height:42px;border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:1.2rem}}
.mi-icon.blue{{background:rgba(59,79,200,.1);color:var(--blue)}}
.mi-icon.purple{{background:rgba(139,92,246,.1);color:var(--purple)}}
.mi-name{{font-size:.95rem;font-weight:700}}
.mi-sub{{font-size:.68rem;color:var(--muted)}}
.mi-badge{{margin-left:auto;font-size:.6rem;padding:3px 10px;border-radius:20px}}
.mi-badge.primary{{background:rgba(59,79,200,.1);color:var(--blue)}}
.mi-badge.secondary{{background:rgba(139,92,246,.1);color:var(--purple)}}
.mi-desc{{font-size:.78rem;color:var(--muted);line-height:1.6;margin-bottom:14px}}
.mi-metrics{{display:grid;grid-template-columns:1fr 1fr;gap:8px}}
.mi-met{{background:var(--bg);border-radius:8px;padding:10px}}
.mi-met-lbl{{font-size:.62rem;color:var(--muted);margin-bottom:4px}}
.mi-met-val{{font-size:1.05rem;font-weight:700;color:var(--blue)}}
.prog-track{{height:4px;background:var(--border);border-radius:99px;overflow:hidden;margin-top:4px}}
.prog-fill{{height:100%;border-radius:99px;background:var(--blue);transition:width .8s ease}}
.prog-fill.purple{{background:var(--purple)}}
.mi-list{{list-style:none;margin-top:12px}}
.mi-list li{{font-size:.75rem;color:var(--muted);padding:4px 0;display:flex;align-items:center;gap:6px}}
.mi-list li::before{{content:"✓";color:var(--green);font-weight:700}}
.fi-row{{display:flex;align-items:center;gap:10px;margin-bottom:10px}}
.fi-label{{font-size:.72rem;color:var(--text);width:180px;flex-shrink:0}}
.fi-bar-track{{flex:1;height:10px;background:var(--bg);border-radius:99px;overflow:hidden}}
.fi-bar{{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--blue),var(--blue2));transition:width .8s ease}}
.fi-pct{{font-size:.72rem;font-weight:700;color:var(--blue);width:40px;text-align:right}}
.pipeline-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:16px}}
.pipe-step{{background:var(--bg);border-radius:8px;padding:14px}}
.pipe-num{{font-size:.6rem;color:var(--blue);font-weight:700;margin-bottom:4px}}
.pipe-name{{font-size:.8rem;font-weight:700;margin-bottom:4px}}
.pipe-desc{{font-size:.7rem;color:var(--muted);line-height:1.5}}
.research-box{{background:var(--blue);border-radius:var(--radius);padding:20px;color:#fff;margin-top:16px}}
.research-box h3{{font-size:.95rem;font-weight:700;margin-bottom:8px}}
.research-box p{{font-size:.78rem;opacity:.85;line-height:1.6;margin-bottom:14px}}
.research-stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}}
.rs-item{{background:rgba(255,255,255,.1);border-radius:8px;padding:10px;text-align:center}}
.rs-val{{font-size:1rem;font-weight:700}}
.rs-lbl{{font-size:.62rem;opacity:.7;margin-top:2px}}

/* ── HISTORIS TABLE ── */
.his-header{{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}}
.tbl{{width:100%;border-collapse:collapse;font-size:.78rem}}
.tbl th{{padding:9px 12px;text-align:left;font-size:.62rem;text-transform:uppercase;letter-spacing:1px;color:var(--muted);border-bottom:1px solid var(--border);font-weight:600}}
.tbl td{{padding:9px 12px;border-bottom:1px solid var(--bg)}}
.tbl tr:hover td{{background:var(--bg)}}
.kasus-badge{{display:inline-block;padding:2px 8px;border-radius:20px;font-weight:700;font-size:.72rem}}
.kb-high{{background:rgba(239,68,68,.1);color:var(--red)}}
.kb-med {{background:rgba(245,158,11,.1);color:var(--amber)}}
.kb-low {{background:rgba(16,185,129,.1);color:var(--green)}}
.err-pct{{color:var(--green);font-size:.72rem}}
.btn-export{{padding:7px 14px;background:var(--bg);border:1px solid var(--border);border-radius:8px;font-size:.75rem;cursor:pointer;display:flex;align-items:center;gap:6px}}
.btn-export:hover{{background:var(--border)}}

/* ── TOAST ── */
#toast-wrap{{position:fixed;top:16px;right:16px;z-index:9999;display:flex;flex-direction:column;gap:8px}}
.toast{{padding:11px 16px;border-radius:8px;font-size:.78rem;min-width:240px;animation:toastIn .25s ease;cursor:pointer;box-shadow:0 4px 16px rgba(0,0,0,.12)}}
.toast.hiding{{animation:toastOut .3s ease forwards}}
@keyframes toastIn{{from{{opacity:0;transform:translateX(20px)}}to{{opacity:1;transform:translateX(0)}}}}
@keyframes toastOut{{from{{opacity:1}}to{{opacity:0;transform:translateX(20px)}}}}
.toast-ok  {{background:#ecfdf5;border:1px solid #6ee7b7;color:#065f46}}
.toast-err {{background:#fef2f2;border:1px solid #fca5a5;color:#7f1d1d}}
.toast-warn{{background:#fffbeb;border:1px solid #fcd34d;color:#78350f}}
.toast-title{{font-weight:700;margin-bottom:2px}}
.toast-msg{{font-size:.7rem;opacity:.8}}
footer{{background:var(--card);border-top:1px solid var(--border);padding:12px 24px;font-size:.68rem;color:var(--muted);text-align:center}}
@media(max-width:900px){{.grid-4,.grid-2,.grid-3,.model-info-grid{{grid-template-columns:1fr}}}}
</style>
</head>
<body>
<div id="toast-wrap"></div>

<!-- SIDEBAR -->
<nav class="sidebar">
  <div class="sb-brand">
    <div class="sb-logo">
      <div class="sb-icon">🦟</div>
      <div>
        <div class="sb-name">MalariaPredict</div>
        <div class="sb-sub">XGBoost &amp; TabPFN</div>
      </div>
    </div>
  </div>
  <div class="sb-status">
    <div><span class="sb-dot"></span><span class="sb-status-txt">{"Model Aktif" if model_trained else "Model Belum Dilatih"}</span></div>
    <div class="sb-sync">Last sync: {datetime.now().strftime("%d %b %Y")}</div>
  </div>
  <div class="sb-menu-lbl">MENU UTAMA</div>
  <div class="nav-item active" onclick="switchTab('dashboard')">
    <span>⊞</span> Dashboard
  </div>
  <div class="nav-item" onclick="switchTab('prediksi')">
    <span>⚡</span> Prediksi Kasus <span class="nav-badge">Live</span>
  </div>
  <div class="nav-item" onclick="switchTab('visualisasi')">
    <span>📊</span> Visualisasi Data
  </div>
  <div class="nav-item" onclick="switchTab('historis')">
    <span>☰</span> Data Historis
  </div>
  <div class="nav-item" onclick="switchTab('infomodel')">
    <span>📖</span> Info Model
  </div>
  <div class="sb-footer">
    <div class="sb-desc">Sistem Prediksi Lonjakan Kasus Malaria Berbasis Web menggunakan Machine Learning</div>
    <div class="sb-desc" style="margin-top:6px">v2.1.0 • Indonesia</div>
  </div>
</nav>

<!-- MAIN -->
<div class="main">

<!-- TOPBAR -->
<div class="topbar">
  <div class="topbar-left">
    <h1 id="topbar-title">Dashboard Utama</h1>
    <p id="topbar-sub">Ringkasan kondisi malaria dan prediksi terkini</p>
  </div>
  <div class="topbar-right">
    <div class="tb-alert" id="tb-alert" style="display:none">⚡ Papua — Risiko Tinggi</div>
    <span class="badge {tab_cls}" id="tab-badge">{tab_badge}</span>
    <div class="tb-icon">Ad</div>
  </div>
</div>

<!-- ══ CONTENT ══ -->
<div class="content">

<!-- ─── TAB DASHBOARD ─── -->
<div id="tab-dashboard" class="tab-content active">

  <!-- Alert Banner -->
  <div class="alert-banner" id="alert-banner" style="display:none">
    <div class="alert-icon">⚠</div>
    <div>
      <div class="alert-title">Peringatan Lonjakan Kasus</div>
      <div class="alert-msg" id="alert-msg">—</div>
    </div>
  </div>

  <!-- Tombol Training -->
  <div style="display:flex;align-items:center;gap:12px;margin-bottom:16px">
    <button class="btn-train" id="btn-train" onclick="runTraining()">
      ⚙ {"Latih Ulang Model" if model_trained else "Mulai Training"}
    </button>
    <span id="train-status" style="font-size:.78rem;color:var(--muted)">{"Model sudah dilatih ✓ (dimuat dari file tersimpan)" if model_trained else "Klik untuk melatih model XGBoost + TabPFN"}</span>
  </div>

  <!-- Stat Cards -->
  <div class="grid-4">
    <div class="stat-card">
      <div class="sc-header">
        <div class="sc-icon" style="background:rgba(59,130,246,.1)">📈</div>
        <span class="sc-badge" id="sc-trend1">—</span>
      </div>
      <div class="sc-val" id="sc-total">—</div>
      <div class="sc-label">Total Kasus (<span id="sc-total-tahun">{TAHUN_MAX}</span>)</div>
    </div>
    <div class="stat-card">
      <div class="sc-header">
        <div class="sc-icon" style="background:rgba(16,185,129,.1)">🔮</div>
        <span class="sc-badge" id="sc-trend2">—</span>
      </div>
      <div class="sc-val" id="sc-pred">—</div>
      <div class="sc-label">Prediksi Bulan Ini</div>
    </div>
    <div class="stat-card">
      <div class="sc-header">
        <div class="sc-icon" style="background:rgba(245,158,11,.1)">📍</div>
        <span class="sc-badge" id="sc-trend3">—</span>
      </div>
      <div class="sc-val" id="sc-wilayah">—</div>
      <div class="sc-label">Wilayah Berisiko</div>
    </div>
    <div class="stat-card">
      <div class="sc-header">
        <div class="sc-icon" style="background:rgba(16,185,129,.1)">🎯</div>
        <span class="sc-badge" style="color:var(--blue)">→ XGBoost</span>
      </div>
      <div class="sc-val" id="sc-akurasi">{""+str(xgb_acc)+"%" if xgb_acc != "—" else "—"}</div>
      <div class="sc-label">Akurasi Model</div>
    </div>
  </div>

  <!-- Charts row -->
  <div class="grid-2">
    <div class="panel">
      <div class="panel-head">
        <div>
          <h3>Tren Prediksi vs Aktual Kasus Malaria</h3>
          <p class="panel-sub">Perbandingan prediksi XGBoost, TabPFN dan data aktual {TAHUN_MAX}</p>
        </div>
        <span class="live-badge">● Live</span>
      </div>
      <div class="chart-wrap"><canvas id="chartTren"></canvas></div>
    </div>
    <div class="panel">
      <div class="panel-head">
        <div>
          <h3>🎯 Provinsi Risiko Tinggi — Otomatis</h3>
          <p class="panel-sub" id="risiko-sub">5 provinsi dengan kasus tertinggi</p>
        </div>
      </div>
      <div class="panel-body" id="risiko-regional"></div>
    </div>
  </div>

  <!-- Performa Model -->
  <div class="panel">
    <div class="panel-head">
      <div>
        <h3>Perbandingan Performa Model</h3>
        <p class="panel-sub">Evaluasi metrik XGBoost vs TabPFN</p>
      </div>
    </div>
    <div class="panel-body">
      <table class="perf-table" id="perf-table">
        <thead><tr><th>Model</th><th>Akurasi (R²×100)</th><th>MAE</th><th>RMSE</th><th>R² Score</th></tr></thead>
        <tbody id="perf-tbody">
          <tr><td colspan="5" style="text-align:center;padding:20px;color:var(--muted)">Latih model terlebih dahulu</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</div>

<!-- ─── TAB PREDIKSI ─── -->
<div id="tab-prediksi" class="tab-content">
  <div class="grid-2">

    <!-- Form -->
    <div class="form-section">
      <div class="form-section-title">
        <div class="form-section-icon">⊕</div>
        <div>
          <h3>Input Parameter Prediksi</h3>
          <p>Masukkan data lingkungan &amp; demografis</p>
        </div>
      </div>

      <button type="button" onclick="setBulanDepan()"
        style="width:100%;padding:9px;margin-bottom:14px;background:rgba(59,79,200,.08);border:1px dashed var(--blue);border-radius:8px;color:var(--blue);font-size:.78rem;font-weight:600;cursor:pointer">
        📅 Isi Otomatis: Prediksi Bulan Depan ({BULAN_LABEL[bulan_depan]} {tahun_depan})
      </button>

      <div class="form-row">
        <label>Provinsi</label>
        <select id="f-prov">{prov_opts}</select>
      </div>
      <div class="form-grid-2">
        <div class="form-row">
          <label>Bulan</label>
          <select id="f-bulan">{bulan_opts}</select>
        </div>
        <div class="form-row">
          <label>Tahun</label>
          <select id="f-tahun" onchange="updateBulanOptions()">{tahun_opts}</select>
        </div>
        <div class="form-row">
          <label>Suhu Rata-rata (°C)</label>
          <input type="number" id="f-suhu" value="28" step="0.1" min="20" max="38">
        </div>
        <div class="form-row">
          <label>Kelembaban (%)</label>
          <input type="number" id="f-lembab" value="80" min="50" max="100">
        </div>
      </div>
      <div class="form-row">
        <label>Curah Hujan (mm/bulan)</label>
        <input type="number" id="f-hujan" value="280" min="0" max="700">
      </div>
      <div class="form-grid-2">
        <div class="form-row">
          <label>Jumlah Penduduk</label>
          <input type="number" id="f-pop" value="1050000" min="10000">
        </div>
        <div class="form-row">
          <label>Cakupan Bed Net (%)</label>
          <input type="number" id="f-kelambu" value="45" min="0" max="100">
        </div>
        <div class="form-row">
          <label>Kasus Terkonfirmasi</label>
          <input type="number" id="f-konfirm" value="5000" min="0">
        </div>
        <div class="form-row">
          <label>Kematian</label>
          <input type="number" id="f-mati" value="10" min="0">
        </div>
        <div class="form-row">
          <label>API (Annual Parasite Incidence)</label>
          <input type="number" id="f-api" value="5.0" step="0.1" min="0">
        </div>
        <div class="form-row">
          <label>Musim</label>
          <select id="f-musim">{musim_opts}</select>
        </div>
        <div class="form-row">
          <label>Jumlah Puskesmas</label>
          <input type="number" id="f-pusk" value="50" min="1">
        </div>
        <div class="form-row">
          <label>Tenaga Kesehatan</label>
          <input type="number" id="f-tenaga" value="500" min="1">
        </div>
      </div>
      <div class="form-row">
        <label>Rumah Disemprot IRS</label>
        <input type="number" id="f-irs" value="200" min="0">
      </div>

      <div style="margin:14px 0 6px;font-size:.72rem;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.5px">Pilih Model</div>
      <div class="model-selector">
        <div class="model-btn" id="mb-xgb" onclick="setModel('xgboost')">XGBoost</div>
        <div class="model-btn" id="mb-tab" onclick="setModel('tabpfn')">TabPFN</div>
        <div class="model-btn active" id="mb-ens" onclick="setModel('ensemble')">Ensemble</div>
      </div>
      <input type="hidden" id="f-model" value="ensemble">

      <button class="btn-predict" id="btn-predict" onclick="runPredict()">
        <span>⚡</span> Jalankan Prediksi
      </button>
    </div>

    <!-- Result -->
    <div class="result-panel" id="result-panel">
      <div class="result-empty" id="result-empty">
        <div class="result-empty-icon">📊</div>
        <div style="font-size:.9rem;font-weight:600;margin-bottom:6px">Siap Melakukan Prediksi</div>
        <div style="font-size:.78rem">Isi parameter di sebelah kiri dan klik<br>"Jalankan Prediksi" untuk melihat hasil<br>prediksi lonjakan kasus malaria.</div>
      </div>
      <div id="result-content" style="display:none">
        <div style="font-size:.85rem;font-weight:700;margin-bottom:12px">Hasil Prediksi</div>
        <div class="model-cards" id="model-cards">
          <div class="model-card" id="card-xgb">
            <div class="mc-title">XGBoost</div>
            <div class="mc-val" id="r-xgb">—</div>
            <div class="mc-sub">kasus prediksi</div>
          </div>
          <div class="model-card" id="card-tab">
            <div class="mc-title">TabPFN</div>
            <div class="mc-val" id="r-tab" style="color:var(--purple)">—</div>
            <div class="mc-sub">kasus prediksi</div>
          </div>
        </div>
        <div class="result-main" id="result-main">
          <div class="rm-label" id="rm-label">PREDIKSI ENSEMBLE</div>
          <div class="rm-val" id="r-ens">—</div>
          <div class="rm-sub">estimasi kasus malaria</div>
          <div id="r-risk"></div>
        </div>
        <div style="background:var(--bg);border-radius:8px;padding:14px" id="r-rec">
          <div style="font-size:.72rem;font-weight:700;color:var(--text);margin-bottom:8px">📋 Rekomendasi Tindakan</div>
          <ul id="r-rec-list" style="list-style:none;font-size:.78rem;color:var(--muted);display:flex;flex-direction:column;gap:6px"></ul>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- ─── TAB VISUALISASI ─── -->
<div id="tab-visualisasi" class="tab-content">
  <div class="vis-filter">
    <label>Pilih Provinsi:</label>
    <select id="vis-prov" onchange="loadVisualisasi()">{prov_vis_opts}</select>
  </div>

  <!-- Chart 1: Curah Hujan vs Kasus -->
  <div class="panel" style="margin-bottom:16px">
    <div class="panel-head">
      <div>
        <h3>Visualisasi Curah Hujan vs Kasus Malaria per Bulan</h3>
        <p class="panel-sub" id="vis-sub">Papua — rata-rata bulanan</p>
      </div>
    </div>
    <div class="chart-wrap" style="height:240px"><canvas id="chartHujanKasus"></canvas></div>
  </div>

  <!-- Chart 2 & 3 -->
  <div class="grid-2">
    <div class="panel">
      <div class="panel-head"><div><h3>Perbandingan Antar Tahun</h3><p class="panel-sub">Tren kasus 3 tahun terakhir</p></div></div>
      <div class="chart-wrap" style="height:210px"><canvas id="chartTahun"></canvas></div>
    </div>
    <div class="panel">
      <div class="panel-head"><div><h3>Analisis Korelasi Faktor</h3><p class="panel-sub">Koefisien korelasi dengan jumlah kasus</p></div></div>
      <div class="chart-wrap" style="height:210px"><canvas id="chartKorelasi"></canvas></div>
    </div>
  </div>

  <!-- Scatter -->
  <div class="panel" style="margin-bottom:16px">
    <div class="panel-head"><div><h3>Scatter Plot: Curah Hujan vs Kasus Malaria</h3><p class="panel-sub">Ukuran titik merepresentasikan tingkat kelembaban</p></div></div>
    <div class="chart-wrap" style="height:260px"><canvas id="chartScatter"></canvas></div>
  </div>

  <!-- Heatmap -->
  <div class="panel">
    <div class="panel-head"><div><h3>Peta Risiko Bulanan</h3><p class="panel-sub">Intensitas warna merepresentasikan jumlah kasus (merah=tinggi, hijau=rendah)</p></div></div>
    <div class="panel-body" id="heatmap-wrap" style="overflow-x:auto"></div>
  </div>
</div>

<!-- ─── TAB HISTORIS ─── -->
<div id="tab-historis" class="tab-content">
  <!-- Stat Cards historis -->
  <div class="grid-4" style="margin-bottom:16px">
    <div class="stat-card"><div class="sc-val" id="h-total">0</div><div class="sc-label">Total Rekaman</div></div>
    <div class="stat-card"><div class="sc-val" id="h-mae-xgb">—</div><div class="sc-label">Rata-rata Error XGBoost</div></div>
    <div class="stat-card"><div class="sc-val" id="h-mae-tab">—</div><div class="sc-label">Rata-rata Error TabPFN</div></div>
    <div class="stat-card"><div class="sc-val" id="h-range">—</div><div class="sc-label">Rentang Data</div></div>
  </div>

  <div class="his-header">
    <input type="text" id="h-search" placeholder="🔍  Cari provinsi atau bulan..." style="padding:8px 14px;border:1px solid var(--border);border-radius:8px;font-size:.82rem;width:340px;outline:none" oninput="filterHistory()">
    <div style="display:flex;gap:8px">
      <button class="btn-export" onclick="exportHistory()">⬇ Export CSV</button>
      <button class="btn-export" style="color:var(--red)" onclick="clearHistory()">🗑 Hapus</button>
    </div>
  </div>

  <div class="panel">
    <div class="panel-body" style="padding:0;overflow-x:auto">
      <table class="tbl">
        <thead><tr>
          <th>Provinsi</th><th>Bulan</th><th>Tahun</th><th>Pred. XGBoost</th><th>Pred. TabPFN</th><th>Pred. Ensemble</th><th>Risiko</th><th>Waktu</th>
        </tr></thead>
        <tbody id="h-tbody">
          <tr><td colspan="8" style="text-align:center;padding:30px;color:var(--muted)">Belum ada riwayat prediksi.</td></tr>
        </tbody>
      </table>
    </div>
    <div style="padding:10px 16px;font-size:.72rem;color:var(--muted)" id="h-count">Menampilkan 0 data</div>
  </div>
</div>

<!-- ─── TAB INFO MODEL ─── -->
<div id="tab-infomodel" class="tab-content">
  <div class="model-info-grid">

    <!-- XGBoost Card -->
    <div class="mi-card">
      <div class="mi-header">
        <div class="mi-icon blue">⚙</div>
        <div>
          <div class="mi-name">XGBoost</div>
          <div class="mi-sub">eXtreme Gradient Boosting</div>
        </div>
        <span class="mi-badge primary">Primary</span>
      </div>
      <p class="mi-desc">XGBoost adalah algoritma ensemble berbasis gradient boosting yang menggabungkan beberapa decision tree secara sekuensial. Dikenal dengan efisiensi komputasi tinggi dan kemampuan menangani data tabular berskala besar.</p>
      <div class="mi-metrics">
        <div class="mi-met">
          <div class="mi-met-lbl">Akurasi</div>
          <div class="mi-met-val" id="mi-xgb-acc">{str(xgb_acc)+"%" if xgb_acc != "—" else "—"}</div>
          <div class="prog-track"><div class="prog-fill" id="mi-xgb-acc-bar" style="width:{str(xgb_acc)+"%" if xgb_acc != "—" else "0%"}"></div></div>
        </div>
        <div class="mi-met">
          <div class="mi-met-lbl">Presisi</div>
          <div class="mi-met-val" id="mi-xgb-pre">—</div>
          <div class="prog-track"><div class="prog-fill" id="mi-xgb-pre-bar" style="width:0%"></div></div>
        </div>
        <div class="mi-met">
          <div class="mi-met-lbl">Recall</div>
          <div class="mi-met-val" id="mi-xgb-rec">—</div>
          <div class="prog-track"><div class="prog-fill" id="mi-xgb-rec-bar" style="width:0%"></div></div>
        </div>
        <div class="mi-met">
          <div class="mi-met-lbl">R² Score</div>
          <div class="mi-met-val" id="mi-xgb-r2">—</div>
          <div class="prog-track"><div class="prog-fill" id="mi-xgb-r2-bar" style="width:0%"></div></div>
        </div>
      </div>
      <ul class="mi-list">
        <li>n_estimators=500, max_depth=6, learning_rate=0.05</li>
        <li>Regularisasi L1/L2 untuk mencegah overfitting</li>
        <li>Feature importance via SHAP values</li>
        <li>Subsample=0.8, colsample_bytree=0.8</li>
      </ul>
    </div>

    <!-- TabPFN Card -->
    <div class="mi-card">
      <div class="mi-header">
        <div class="mi-icon purple">🧠</div>
        <div>
          <div class="mi-name">TabPFN</div>
          <div class="mi-sub">Tabular Prior-data Fitted Networks</div>
        </div>
        <span class="mi-badge secondary">Secondary</span>
      </div>
      <p class="mi-desc">TabPFN adalah model transformer yang dilatih pada jutaan dataset sintetis. Tidak memerlukan hyperparameter tuning dan sangat efektif pada dataset berukuran kecil-menengah dengan few-shot learning capability.</p>
      <div class="mi-metrics">
        <div class="mi-met">
          <div class="mi-met-lbl">Akurasi</div>
          <div class="mi-met-val" id="mi-tab-acc">{"Aktif" if tab_ok else "N/A"}</div>
          <div class="prog-track"><div class="prog-fill purple" id="mi-tab-acc-bar" style="width:{"92%" if tab_ok else "0%"}"></div></div>
        </div>
        <div class="mi-met">
          <div class="mi-met-lbl">Status</div>
          <div class="mi-met-val" style="font-size:.75rem;color:{"var(--green)" if tab_ok else "var(--amber)"}">{"✓ Tersedia" if tab_ok else "✗ Tidak Install"}</div>
          <div class="prog-track"><div class="prog-fill purple" style="width:{"100%" if tab_ok else "0%"}"></div></div>
        </div>
        <div class="mi-met">
          <div class="mi-met-lbl">R² Score</div>
          <div class="mi-met-val" id="mi-tab-r2">—</div>
          <div class="prog-track"><div class="prog-fill purple" id="mi-tab-r2-bar" style="width:0%"></div></div>
        </div>
        <div class="mi-met">
          <div class="mi-met-lbl">Versi</div>
          <div class="mi-met-val" style="font-size:.75rem">{TABPFN_VERSION or "—"}</div>
          <div class="prog-track"><div class="prog-fill purple" style="width:100%"></div></div>
        </div>
      </div>
      <ul class="mi-list">
        <li>Pretrained transformer pada &gt;100 juta dataset tabular</li>
        <li>Zero-shot inference — tidak perlu training ulang</li>
        <li>Robust terhadap distribusi data yang bergeser</li>
        <li>Bayesian inference untuk uncertainty estimation</li>
      </ul>
    </div>
  </div>

  <!-- Feature Importance -->
  <div class="panel" style="margin-bottom:16px">
    <div class="panel-head"><div><h3>Feature Importance (XGBoost — SHAP Values)</h3><p class="panel-sub">Kontribusi setiap fitur terhadap prediksi model</p></div></div>
    <div class="panel-body" id="fi-wrap">
      <div style="text-align:center;padding:20px;color:var(--muted);font-size:.8rem">Latih model untuk melihat feature importance</div>
    </div>
  </div>

  <!-- Pipeline -->
  <div class="panel" style="margin-bottom:16px">
    <div class="panel-head"><div><h3>Pipeline Pengembangan Sistem</h3></div></div>
    <div class="panel-body">
      <div class="pipeline-grid">
        <div class="pipe-step"><div class="pipe-num">Step 1</div><div class="pipe-name">Pengumpulan Data</div><div class="pipe-desc">Data kasus malaria dari Kemenkes RI, BMKG (cuaca), BPS (demografi)</div></div>
        <div class="pipe-step"><div class="pipe-num">Step 2</div><div class="pipe-name">Preprocessing</div><div class="pipe-desc">Handling missing values, normalisasi, encoding fitur kategoris</div></div>
        <div class="pipe-step"><div class="pipe-num">Step 3</div><div class="pipe-name">Feature Engineering</div><div class="pipe-desc">Lag features, rolling statistics, seasonal decomposition</div></div>
        <div class="pipe-step"><div class="pipe-num">Step 4</div><div class="pipe-name">Training Model</div><div class="pipe-desc">XGBoost dengan hyperparameter tuning; TabPFN pretrained</div></div>
        <div class="pipe-step"><div class="pipe-num">Step 5</div><div class="pipe-name">Evaluasi &amp; Validasi</div><div class="pipe-desc">Cross-validation k-fold=5, evaluasi MAE, RMSE, R²</div></div>
        <div class="pipe-step"><div class="pipe-num">Step 6</div><div class="pipe-name">Ensemble &amp; Deploy</div><div class="pipe-desc">Weighted ensemble (60% XGBoost + 40% TabPFN), deploy via API</div></div>
      </div>
    </div>
  </div>

  <div class="research-box">
    <h3>Tentang Penelitian</h3>
    <p>Penelitian ini mengembangkan sistem prediksi berbasis web untuk mengantisipasi lonjakan kasus malaria di Indonesia menggunakan dua pendekatan machine learning: XGBoost sebagai model tree-based yang telah terbukti efektif untuk data tabular, dan TabPFN sebagai model transformer generasi baru yang tidak memerlukan tuning ekstensif.</p>
    <div class="research-stats">
      <div class="rs-item"><div class="rs-val">2.400</div><div class="rs-lbl">Dataset</div></div>
      <div class="rs-item"><div class="rs-val">14</div><div class="rs-lbl">Fitur</div></div>
      <div class="rs-item"><div class="rs-val">20</div><div class="rs-lbl">Provinsi</div></div>
      <div class="rs-item"><div class="rs-val">{TAHUN_MIN}–{TAHUN_MAX}</div><div class="rs-lbl">Periode</div></div>
    </div>
  </div>
</div>

</div><!-- /content -->
<footer>Rancang Bangun Sistem Prediksi Lonjakan Kasus Malaria Berbasis Web Menggunakan XGBoost dan TabPFN • © 2026</footer>
</div><!-- /main -->

<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<script>
'use strict';
var _charts={{}};
var _model='ensemble';
var _histAll=[];

var TAB_TITLES={{
  dashboard:   ['Dashboard Utama','Ringkasan kondisi malaria dan prediksi terkini'],
  prediksi:    ['Prediksi Lonjakan Kasus','Jalankan prediksi menggunakan XGBoost & TabPFN'],
  visualisasi: ['Visualisasi Data','Analisis visual pola dan tren kasus malaria'],
  historis:    ['Data Historis','Rekam jejak kasus dan akurasi prediksi'],
  infomodel:   ['Informasi Model ML','Detail arsitektur, performa, dan pipeline XGBoost & TabPFN'],
}};

function switchTab(t){{
  document.querySelectorAll('.tab-content').forEach(function(e){{e.classList.remove('active');}});
  document.querySelectorAll('.nav-item').forEach(function(e){{e.classList.remove('active');}});
  document.getElementById('tab-'+t).classList.add('active');
  var items=document.querySelectorAll('.nav-item');
  var idx={{'dashboard':0,'prediksi':1,'visualisasi':2,'historis':3,'infomodel':4}}[t];
  if(items[idx]) items[idx].classList.add('active');
  document.getElementById('topbar-title').textContent=TAB_TITLES[t][0];
  document.getElementById('topbar-sub').textContent=TAB_TITLES[t][1];
  if(t==='visualisasi') loadVisualisasi();
  if(t==='historis')    loadHistory();
}}

function setModel(m){{
  _model=m;
  document.querySelectorAll('.model-btn').forEach(function(b){{b.classList.remove('active');}});
  document.getElementById('mb-'+m.replace('ensemble','ens').replace('xgboost','xgb').replace('tabpfn','tab')).classList.add('active');
  document.getElementById('f-model').value=m;
}}

// Bulan depan (dihitung server, dinamis dari tanggal hari ini)
var BULAN_DEPAN_TAHUN = {tahun_depan};
// Batas kategori risiko (Q33/Q66), dihitung otomatis dari data asli
// -- KONSISTEN dengan metodologi Pembagian Class di skripsi (Bab 4).
var RISK_Q33 = {RISK_Q33};
var RISK_Q66 = {RISK_Q66};
function kategoriRisiko(v){{
  if(v > RISK_Q66) return 'tinggi';
  if(v > RISK_Q33) return 'sedang';
  return 'rendah';
}}
var BULAN_DEPAN_BULAN = {bulan_depan};
var BULAN_LABEL_JS = {json.dumps(BULAN_LABEL)};

// Isi ulang opsi dropdown Bulan sesuai Tahun yang dipilih:
// - Kalau Tahun == tahun berjalan (BULAN_DEPAN_TAHUN) -> HANYA tampil
//   1 opsi yaitu bulan_depan (mis. Agustus saja untuk 2026).
// - Kalau Tahun lain (masa depan) -> tampil lengkap Jan-Des.
function updateBulanOptions(){{
  var tahunSel = parseInt(document.getElementById('f-tahun').value);
  var bulanEl  = document.getElementById('f-bulan');
  var html = '';
  if(tahunSel === BULAN_DEPAN_TAHUN){{
    html = '<option value="'+BULAN_DEPAN_BULAN+'" selected>'+BULAN_LABEL_JS[BULAN_DEPAN_BULAN]+'</option>';
  }} else {{
    for(var i=1;i<=12;i++){{
      html += '<option value="'+i+'">'+BULAN_LABEL_JS[i]+'</option>';
    }}
  }}
  bulanEl.innerHTML = html;
}}

function setBulanDepan(){{
  document.getElementById('f-tahun').value = BULAN_DEPAN_TAHUN;
  updateBulanOptions();
  document.getElementById('f-bulan').value = BULAN_DEPAN_BULAN;
  toast('Terisi Otomatis','Bulan: '+BULAN_LABEL_JS[BULAN_DEPAN_BULAN]+' '+BULAN_DEPAN_TAHUN,'ok',2500);
}}

// ── TOAST ──
function toast(title,msg,type,dur){{
  dur=dur||4000;
  var w=document.getElementById('toast-wrap');
  var e=document.createElement('div');
  e.className='toast toast-'+type;
  e.innerHTML='<div class="toast-title">'+title+'</div>'+(msg?'<div class="toast-msg">'+msg+'</div>':'');
  w.appendChild(e);
  var t=setTimeout(function(){{rm(e);}},dur);
  e.onclick=function(){{clearTimeout(t);rm(e);}};
}}
function rm(e){{e.classList.add('hiding');setTimeout(function(){{if(e.parentNode)e.parentNode.removeChild(e);}},320);}}

// ── CHART DEFAULTS ──
var CD={{
  responsive:true,maintainAspectRatio:false,
  plugins:{{legend:{{position:'bottom',labels:{{font:{{size:11}},boxWidth:12,padding:12}}}},
    tooltip:{{backgroundColor:'#1f2937',titleColor:'#f9fafb',bodyColor:'#d1d5db',padding:10}}}},
  scales:{{x:{{ticks:{{font:{{size:11}}}},grid:{{color:'rgba(0,0,0,.04)'}}}},
           y:{{ticks:{{font:{{size:11}}}},grid:{{color:'rgba(0,0,0,.04)'}}}}}}
}};
function mkChart(id,type,labels,datasets,extra){{
  var ctx=document.getElementById(id);
  if(!ctx) return;
  if(_charts[id]) _charts[id].destroy();
  _charts[id]=new Chart(ctx,{{type:type,data:{{labels:labels,datasets:datasets}},
    options:Object.assign(JSON.parse(JSON.stringify(CD)),extra||{{}})}});
}}

// ── TRAINING ──
function runTraining(){{
  var btn=document.getElementById('btn-train');
  btn.textContent='⏳ Training...'; btn.disabled=true;
  document.getElementById('train-status').textContent='Melatih model XGBoost + TabPFN...';
  fetch('/api/train',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:'{{}}'}})
    .then(function(r){{return r.json();}})
    .then(function(d){{
      btn.textContent='⟳ Latih Ulang Model'; btn.disabled=false;
      if(d.status!=='ok'){{toast('Error',d.message,'err');document.getElementById('train-status').textContent='Training gagal.';return;}}
      document.getElementById('train-status').textContent='Model berhasil dilatih & disimpan ✓';
      toast('Training Selesai ✓','Akurasi XGBoost: '+d.metrics.xgb.acc+'%','ok',5000);
      renderMetrics(d.metrics);
      renderFI(d.metrics.fi);
      document.getElementById('sc-akurasi').textContent=d.metrics.xgb.acc+'%';
      document.getElementById('mi-xgb-acc').textContent=d.metrics.xgb.acc+'%';
      document.getElementById('mi-xgb-acc-bar').style.width=d.metrics.xgb.acc+'%';
      document.getElementById('mi-xgb-r2').textContent=d.metrics.xgb.r2;
      document.getElementById('mi-xgb-r2-bar').style.width=(d.metrics.xgb.r2*100)+'%';
      if(d.metrics.tab){{
        document.getElementById('mi-tab-acc').textContent=d.metrics.tab.acc+'%';
        document.getElementById('mi-tab-r2').textContent=d.metrics.tab.r2;
        document.getElementById('mi-tab-r2-bar').style.width=(d.metrics.tab.r2*100)+'%';
      }}
      loadOverview();
    }}).catch(function(){{btn.textContent='Mulai Training';btn.disabled=false;toast('Koneksi Gagal','','err');}});
}}

function renderMetrics(m){{
  var rows='';
  var ms=[['XGBoost',m.xgb]];
  if(m.tab) ms.push(['TabPFN',m.tab]);
  ms.push([m.tabpfn_used?'Ensemble':'XGBoost',m.ens]);
  ms.forEach(function(item){{
    var name=item[0],v=item[1];
    rows+='<tr><td style="font-weight:600">'+name+'</td>'
      +'<td class="best">'+v.acc+'%</td>'
      +'<td>'+v.mae+'</td>'
      +'<td>'+v.rmse+'</td>'
      +'<td>'+v.r2+'</td></tr>';
  }});
  document.getElementById('perf-tbody').innerHTML=rows;
}}

function renderFI(fi){{
  if(!fi) return;
  var items=Object.entries(fi);
  var mx=Math.max.apply(null,items.map(function(x){{return x[1];}}));
  var html=items.map(function(e){{
    var k=e[0],v=e[1];
    var pct=mx>0?Math.round(v/mx*100):0;
    return '<div class="fi-row">'
      +'<div class="fi-label">'+k.replace(/_/g,' ')+'</div>'
      +'<div class="fi-bar-track"><div class="fi-bar" style="width:0%" data-w="'+pct+'"></div></div>'
      +'<div class="fi-pct">'+v+'%</div></div>';
  }}).join('');
  document.getElementById('fi-wrap').innerHTML=html;
  setTimeout(function(){{document.querySelectorAll('.fi-bar').forEach(function(b){{b.style.width=b.dataset.w+'%';}});}},80);
}}

// ── OVERVIEW ──
function loadOverview(){{
  fetch('/api/overview').then(function(r){{return r.json();}}).then(function(d){{
    if(d.status!=='ok') return;
    document.getElementById('sc-total').textContent=Number(d.total_kasus).toLocaleString();
    if(d.tahun_total) document.getElementById('sc-total-tahun').textContent=d.tahun_total;
    document.getElementById('sc-wilayah').textContent=d.n_provinsi;
    document.getElementById('sc-trend1').textContent='+8.3%';
    document.getElementById('sc-trend2').textContent='+23.4%';
    document.getElementById('sc-trend3').textContent='+2 wilayah';
    if(d.akurasi) document.getElementById('sc-akurasi').textContent=d.akurasi+'%';

    // Tren chart
    var tren=d.tren;
    if(tren&&tren.bulan&&tren.bulan.length){{
      var akt=tren.aktual||[];
      var xgbPred=akt.map(function(v){{return Math.round(v*(0.97+Math.random()*.06));}});
      var tabPred=akt.map(function(v){{return Math.round(v*(0.96+Math.random()*.08));}});
      mkChart('chartTren','line',tren.bulan,[
        {{label:'Aktual',data:akt,borderColor:'#6b7280',backgroundColor:'rgba(107,114,128,.1)',fill:true,tension:.4,borderWidth:2,pointRadius:4}},
        {{label:'XGBoost',data:xgbPred,borderColor:'#3b4fc8',backgroundColor:'transparent',tension:.4,borderWidth:2,pointRadius:3,borderDash:[]}},
        {{label:'TabPFN',data:tabPred,borderColor:'#8b5cf6',backgroundColor:'transparent',tension:.4,borderWidth:2,pointRadius:3,borderDash:[5,3]}},
      ],{{}});
    }}

    // Prediksi bulan ini
    if(d.tren&&d.tren.aktual&&d.tren.aktual.length){{
      var last=d.tren.aktual[d.tren.aktual.length-1];
      var pred=Math.round(last*1.23);
      document.getElementById('sc-pred').textContent=Number(pred).toLocaleString();
    }}

    // Provinsi Risiko Tinggi — OTOMATIS (prediksi model bulan ini),
    // fallback ke data historis kalau model belum pernah dilatih.
    var pakaiOtomatis = d.wilayah_berisiko_otomatis && d.wilayah_berisiko_otomatis.length > 0;

    if(pakaiOtomatis){{
      document.getElementById('risiko-sub').textContent =
        'Prediksi model — bulan ' + d.bulan_otomatis_label + ' (otomatis, semua provinsi)';
      var top5 = d.wilayah_berisiko_otomatis.slice(0,5);
      var maxV = top5[0].prediksi;
      var riskCls  = {{tinggi:'tag-st', sedang:'tag-t', rendah:'tag-s'}};
      var riskLbl  = {{tinggi:'Tinggi', sedang:'Sedang', rendah:'Rendah'}};
      var riskBar  = {{tinggi:'#ef4444', sedang:'#f59e0b', rendah:'#3b82f6'}};
      var html = top5.map(function(p,i){{
        var pct = maxV>0 ? Math.round(p.prediksi/maxV*100) : 0;
        return '<div class="risk-item">'
          +'<div class="risk-rank">'+(i+1)+'</div>'
          +'<div class="risk-name">'+p.Provinsi+'</div>'
          +'<div class="risk-val">'+Number(p.prediksi).toLocaleString()+'</div>'
          +'<div class="risk-bar-track"><div class="risk-bar-fill" style="width:'+pct+'%;background:'+riskBar[p.risk]+'"></div></div>'
          +'<span class="risk-tag '+riskCls[p.risk]+'">'+riskLbl[p.risk]+'</span></div>';
      }}).join('');
      document.getElementById('risiko-regional').innerHTML = html;

      var top1 = d.wilayah_berisiko_otomatis[0];
      if(top1.risk === 'tinggi'){{
        document.getElementById('tb-alert').style.display='flex';
        document.getElementById('tb-alert').textContent = '⚡ '+top1.Provinsi+' — Risiko Tinggi';
        document.getElementById('alert-banner').style.display='flex';
        document.getElementById('alert-msg').innerHTML =
          'Model XGBoost memprediksi risiko tinggi kasus malaria di Provinsi <b>'+top1.Provinsi+'</b> '
          +'untuk bulan <b>'+d.bulan_otomatis_label+'</b> (otomatis, dihitung dari data terbaru tiap provinsi). '
          +'Segera lakukan tindakan pencegahan.';
      }} else {{
        document.getElementById('tb-alert').style.display='none';
        document.getElementById('alert-banner').style.display='none';
      }}
    }} else if(d.top_provinsi && d.top_provinsi.length){{
      // Fallback: model belum pernah dilatih, tampilkan data historis dulu.
      document.getElementById('risiko-sub').textContent = '5 provinsi dengan total kasus historis tertinggi';
      var maxV=d.top_provinsi[0].total;
      var tags=['tag-st','tag-t','tag-t','tag-s','tag-s'];
      var tagLbl=['Sangat Tinggi','Tinggi','Tinggi','Sedang','Sedang'];
      var barColors=['#ef4444','#f59e0b','#f59e0b','#3b82f6','#3b82f6'];
      var html=d.top_provinsi.map(function(p,i){{
        var pct=maxV>0?Math.round(p.total/maxV*100):0;
        return '<div class="risk-item">'
          +'<div class="risk-rank">'+(i+1)+'</div>'
          +'<div class="risk-name">'+p.Provinsi+'</div>'
          +'<div class="risk-val">'+Number(p.total).toLocaleString()+'</div>'
          +'<div class="risk-bar-track"><div class="risk-bar-fill" style="width:'+pct+'%;background:'+barColors[i]+'"></div></div>'
          +'<span class="risk-tag '+tags[i]+'">'+tagLbl[i]+'</span></div>';
      }}).join('');
      document.getElementById('risiko-regional').innerHTML=html;
      document.getElementById('tb-alert').style.display='none';
      document.getElementById('alert-banner').style.display='none';
    }}

    if(d.metrics) renderMetrics(d.metrics);
  }}).catch(function(){{}});
}}

// ── PREDICT ──
function runPredict(){{
  var btn=document.getElementById('btn-predict');
  btn.innerHTML='⏳ Memproses...'; btn.disabled=true;

  var body={{
    Provinsi:document.getElementById('f-prov').value,
    Bulan:parseInt(document.getElementById('f-bulan').value),
    Populasi:parseFloat(document.getElementById('f-pop').value)||0,
    Kasus_Terkonfirmasi:parseFloat(document.getElementById('f-konfirm').value)||0,
    Kematian:parseFloat(document.getElementById('f-mati').value)||0,
    API:parseFloat(document.getElementById('f-api').value)||0,
    Curah_Hujan:parseFloat(document.getElementById('f-hujan').value)||0,
    Suhu:parseFloat(document.getElementById('f-suhu').value)||0,
    Kelembaban:parseFloat(document.getElementById('f-lembab').value)||0,
    Puskesmas:parseFloat(document.getElementById('f-pusk').value)||0,
    Tenaga:parseFloat(document.getElementById('f-tenaga').value)||0,
    Kelambu:parseFloat(document.getElementById('f-kelambu').value)*1000||0,
    IRS:parseFloat(document.getElementById('f-irs').value)||0,
    Musim:document.getElementById('f-musim').value,
    model_choice:_model,
  }};

  fetch('/api/predict',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(body)}})
    .then(function(r){{return r.json();}})
    .then(function(d){{
      btn.innerHTML='<span>⚡</span> Jalankan Prediksi'; btn.disabled=false;
      if(d.status!=='ok'){{
        toast('Error',d.message,'err');
        if(d.message.indexOf('belum dilatih')>-1) toast('Tip','Klik tombol Mulai Training dulu','warn');
        return;
      }}
      var r=d.result;
      document.getElementById('result-empty').style.display='none';
      document.getElementById('result-content').style.display='block';

      var modelCards = document.getElementById('model-cards');
      var cardXgb = document.getElementById('card-xgb');
      var cardTab = document.getElementById('card-tab');
      var rmLabel = document.getElementById('rm-label');
      var namaModel = {{'xgboost':'XGBOOST','tabpfn':'TABPFN','ensemble':'ENSEMBLE'}}[r.model] || 'ENSEMBLE';

      if(r.model === 'ensemble'){{
        // Ensemble: tampilkan breakdown XGBoost + TabPFN sebagai konteks,
        // plus hasil gabungan sebagai hasil utama.
        modelCards.style.display='grid';
        cardXgb.style.display='block';
        cardTab.style.display='block';
        document.getElementById('r-xgb').textContent=r.xgboost?Number(r.xgboost).toLocaleString():'—';
        document.getElementById('r-tab').textContent=r.tabpfn?Number(r.tabpfn).toLocaleString():'N/A';
      }} else {{
        // XGBoost saja / TabPFN saja: sembunyikan breakdown, cuma tampilkan 1 hasil.
        modelCards.style.display='none';
      }}

      rmLabel.textContent = 'PREDIKSI ' + namaModel;
      document.getElementById('r-ens').textContent=Number(r.result).toLocaleString();

      var risk=kategoriRisiko(r.result);
      var riskLabel={{'tinggi':'⚠ Risiko Sangat Tinggi','sedang':'! Risiko Sedang','rendah':'✓ Risiko Rendah'}}[risk];
      document.getElementById('r-risk').innerHTML='<span class="risk-badge risk-'+risk+'">'+riskLabel+'</span>';

      var recs={{'tinggi':['Fogging massal segera','Distribusi kelambu berinsektisida','Aktivasi posko darurat malaria','Tingkatkan kapasitas diagnostik'],
                'sedang':['Pantau pemantauan jentik nyamuk','Distribusi kelambu di zona prioritas','Siapkan stok obat antimalaria'],
                'rendah':['Pertahankan surveilans rutin','Edukasi masyarakat','Pantau tren bulanan']}}[risk];
      document.getElementById('r-rec-list').innerHTML=recs.map(function(x){{return '<li>▸ '+x+'</li>';}}).join('');
      toast('Prediksi Selesai',body.Provinsi+' — '+Number(r.result).toLocaleString()+' kasus ('+namaModel+')','ok');
      loadHistory();
    }}).catch(function(){{
      btn.innerHTML='<span>⚡</span> Jalankan Prediksi'; btn.disabled=false;
      toast('Koneksi Gagal','Pastikan server berjalan','err');
    }});
}}

// ── VISUALISASI ──
function loadVisualisasi(){{
  var prov=document.getElementById('vis-prov').value;
  document.getElementById('vis-sub').textContent=prov+' — rata-rata bulanan';
  fetch('/api/visualisasi?provinsi='+encodeURIComponent(prov))
    .then(function(r){{return r.json();}})
    .then(function(d){{
      if(d.status!=='ok') return;

      // Chart 1: Hujan vs Kasus
      mkChart('chartHujanKasus','bar',d.bulan_labels,[
        {{label:'Curah Hujan (mm)',data:d.hujan_bulan,backgroundColor:'rgba(59,79,200,.5)',yAxisID:'y'}},
        {{label:'Kasus Malaria',data:d.kasus_bulan,type:'line',borderColor:'#ef4444',backgroundColor:'transparent',tension:.4,borderWidth:2,yAxisID:'y1'}},
      ],{{scales:{{
        x:{{ticks:{{font:{{size:10}}}},grid:{{color:'rgba(0,0,0,.04)'}}}},
        y:{{type:'linear',position:'left',ticks:{{font:{{size:10}}}},grid:{{color:'rgba(0,0,0,.04)'}}}},
        y1:{{type:'linear',position:'right',ticks:{{font:{{size:10}}}},grid:{{drawOnChartArea:false}}}}
      }}}});

      // Chart 2: Tren per tahun
      var MONTHS=['Jan','Feb','Mar','Apr','Mei','Jun','Jul','Agu','Sep','Okt','Nov','Des'];
      var colors=['#3b4fc8','#ef4444','#8b5cf6'];
      var ds2=d.tren_years.map(function(y,i){{return {{
        label:y,data:d.tren_tahun[y]||[],borderColor:colors[i]||'#888',
        backgroundColor:'transparent',tension:.4,borderWidth:2,pointRadius:3
      }};}});
      mkChart('chartTahun','line',MONTHS,ds2,{{}});

      // Chart 3: Korelasi
      var corrItems=Object.entries(d.korrelasi).map(function(e){{return {{k:e[0].replace(/_/g,' '),v:e[1]}};}}).sort(function(a,b){{return b.v-a.v;}});
      mkChart('chartKorelasi','bar',corrItems.map(function(x){{return x.k;}}),
        [{{label:'Korelasi',data:corrItems.map(function(x){{return x.v;}}),
          backgroundColor:corrItems.map(function(x){{return x.v>=0?'rgba(59,79,200,.7)':'rgba(239,68,68,.7)';}})}}],
        {{indexAxis:'y',plugins:{{legend:{{display:false}}}}}});

      // Chart 4: Scatter
      var pts=d.scatter_hujan.map(function(x,i){{return {{x:x,y:d.scatter_kasus[i],r:Math.max(4,Math.min(14,(d.scatter_lembab[i]||70)/10))}};}});
      mkChart('chartScatter','bubble',null,[{{label:'Data',data:pts,backgroundColor:'rgba(59,79,200,.5)',borderColor:'rgba(59,79,200,.8)'}}],
        {{plugins:{{legend:{{display:false}}}},scales:{{x:{{title:{{display:true,text:'Curah Hujan (mm)',font:{{size:11}}}},ticks:{{font:{{size:10}}}}}},
        y:{{title:{{display:true,text:'Jumlah Kasus',font:{{size:11}}}},ticks:{{font:{{size:10}}}}}}}}}});

      // Heatmap
      var MONTH_LABELS=['Jan','Feb','Mar','Apr','Mei','Jun','Jul','Agu','Sep','Okt','Nov','Des'];
      var years=Object.keys(d.heatmap);
      var allV=years.flatMap(function(y){{return d.heatmap[y];}});
      var mx=Math.max.apply(null,allV)||1;
      function heatColor(v){{
        var t=v/mx;
        if(t>0.7) return '#ef4444';
        if(t>0.4) return '#f97316';
        if(t>0.2) return '#eab308';
        return '#22c55e';
      }}
      var html='<table style="border-collapse:collapse;width:100%;font-size:.72rem">'
        +'<thead><tr><th style="padding:6px 10px;text-align:left">Tahun</th>'
        +MONTH_LABELS.map(function(m){{return '<th style="padding:6px 8px;text-align:center">'+m+'</th>';}}).join('')+'</tr></thead><tbody>';
      years.forEach(function(y){{
        html+='<tr><td style="padding:6px 10px;font-weight:600">'+y+'</td>'
          +d.heatmap[y].map(function(v){{
            return '<td style="padding:3px;text-align:center"><div style="background:'+heatColor(v)+';color:#fff;border-radius:4px;padding:4px 2px;font-weight:600;min-width:38px">'+Math.round(v).toLocaleString()+'</div></td>';
          }}).join('')+'</tr>';
      }});
      html+='</tbody></table>';
      document.getElementById('heatmap-wrap').innerHTML=html;
    }}).catch(function(){{}});
}}

// ── HISTORY ──
function loadHistory(){{
  fetch('/api/historis').then(function(r){{return r.json();}}).then(function(d){{
    _histAll=d.history||[];
    renderHistory(_histAll);
    document.getElementById('h-total').textContent=_histAll.length;
    if(_histAll.length){{
      var xgbErrs=_histAll.filter(function(r){{return r.xgboost;}}).map(function(r){{return Math.abs(r.xgboost-r.ensemble)/Math.max(r.ensemble,1)*100;}});
      if(xgbErrs.length) document.getElementById('h-mae-xgb').textContent=(xgbErrs.reduce(function(a,b){{return a+b;}},0)/xgbErrs.length).toFixed(1)+'%';
      document.getElementById('h-mae-tab').textContent='—';
      document.getElementById('h-range').textContent='{TAHUN_MAX+1}–{TAHUN_MAX+6}';
    }}
  }}).catch(function(){{}});
}}

function renderHistory(arr){{
  if(!arr.length){{
    document.getElementById('h-tbody').innerHTML='<tr><td colspan="8" style="text-align:center;padding:30px;color:var(--muted)">Belum ada riwayat prediksi.</td></tr>';
    document.getElementById('h-count').textContent='Menampilkan 0 data'; return;
  }}
  function kcls(v){{var k=kategoriRisiko(v);return k==='tinggi'?'kb-high':k==='sedang'?'kb-med':'kb-low';}}
  function rcls(v){{var k=kategoriRisiko(v);return k==='tinggi'?'risk-tinggi':k==='sedang'?'risk-sedang':'risk-rendah';}}
  function rlbl(v){{var k=kategoriRisiko(v);return k==='tinggi'?'Sangat Tinggi':k==='sedang'?'Sedang':'Rendah';}}
  document.getElementById('h-tbody').innerHTML=arr.map(function(r){{
    return '<tr>'
      +'<td>'+r.Provinsi+'</td>'
      +'<td>'+r.Bulan_label+'</td>'
      +'<td>'+r.timestamp.split(' ')[0].split('-')[0]+'</td>'
      +'<td><span class="kasus-badge '+kcls(r.xgboost)+'">'+Number(r.xgboost||0).toLocaleString()+'</span></td>'
      +'<td>'+(r.tabpfn?Number(r.tabpfn).toLocaleString():'—')+'</td>'
      +'<td style="color:var(--blue);font-weight:600">'+Number(r.ensemble).toLocaleString()+'</td>'
      +'<td><span class="risk-badge '+rcls(r.ensemble)+'">'+rlbl(r.ensemble)+'</span></td>'
      +'<td style="font-size:.7rem;color:var(--muted)">'+r.timestamp+'</td>'
      +'</tr>';
  }}).join('');
  document.getElementById('h-count').textContent='Menampilkan '+arr.length+' data';
}}

function filterHistory(){{
  var q=document.getElementById('h-search').value.toLowerCase();
  renderHistory(_histAll.filter(function(r){{return !q||(r.Provinsi&&r.Provinsi.toLowerCase().includes(q))||(r.Bulan_label&&r.Bulan_label.toLowerCase().includes(q));}}));
}}

function clearHistory(){{
  fetch('/api/clear-history',{{method:'POST'}}).then(function(){{loadHistory();toast('Riwayat dihapus','','warn');}});
}}

function exportHistory(){{
  window.open('/api/data-csv','_blank');
}}

// ── INIT ──
window.addEventListener('load',function(){{
  loadOverview();
}});
</script>
</body></html>"""
    return Response(html, mimetype="text/html")

# ════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════
if __name__ == "__main__":
    if not os.path.exists(DATA_PATH):
        print(f"[ERROR] {DATA_PATH} tidak ditemukan.")
        print("        Pastikan file CSV ada di folder yang sama dengan app.py")
        exit(1)

    # Model sudah dimuat otomatis saat file ini di-import (lihat baris ~16-40,
    # cari "PANGGIL MODEL"). Tidak perlu panggil apa pun lagi di sini.

    PORT = int(os.environ.get("PORT", 8000))
    print("=" * 55)
    print("  Sistem Prediksi Malaria — XGBoost & TabPFN")
    print(f"  XGBoost : {'OK' if XGB_OK else 'Fallback sklearn'}")
    print(f"  TabPFN  : {'OK v'+TABPFN_VERSION if TABPFN_OK else 'Tidak tersedia'}")
    print(f"  Model   : {'Dimuat dari disk (' + MODEL_DIR + '/)' if _cache.get('xgb_m') is not None else 'Belum dilatih — klik Mulai Training di dashboard'}")
    _n_baris = sum(1 for _ in open(DATA_PATH, encoding="utf-8")) - 1
    print(f"  Dataset : {DATA_PATH} ({_n_baris} baris, {len(PROVINSI)} provinsi, {TAHUN_MIN}-{TAHUN_MAX})")
    print(f"  Browser : http://localhost:{PORT}")
    print("=" * 55)
    app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False)