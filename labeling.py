import pandas as pd

from klasifikasi import prediksi_teks_tunggal
from utils_data import normalisasi_label, pilih_kolom_teks


def jalankan_labeling_otomatis(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    kolom_teks = pilih_kolom_teks(df)

    if kolom_teks is None:
        df["label_otomatis"] = "netral"
        return df

    df["label_otomatis"] = df[kolom_teks].fillna("").astype(str).apply(prediksi_teks_tunggal)

    if "label_pakar" in df.columns:
        df["label_pakar"] = df["label_pakar"].apply(normalisasi_label)

    return df
