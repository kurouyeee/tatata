import csv
import re
from pathlib import Path

import pandas as pd

from utils_data import pilih_kolom_teks, siapkan_dataframe


BASE_DIR = Path(__file__).resolve().parent
KAMUS_SENTIMEN_PATH = BASE_DIR / "kamus_sentimen.csv"
KAMUS_CACHE = {"mtime": None, "data": None}

def _bersihkan_teks(teks: str) -> str:
    teks = str(teks).lower()
    teks = re.sub(r"http\S+|www\S+|https\S+", " ", teks)
    teks = re.sub(r"@\w+|#", " ", teks)
    teks = re.sub(r"[^a-zA-Z\s]", " ", teks)
    return re.sub(r"\s+", " ", teks).strip()


def _baca_bobot(nilai) -> float:
    nilai = str(nilai or "1").strip().replace(",", ".")
    try:
        return float(nilai)
    except ValueError as exc:
        raise ValueError(f"Bobot kamus harus angka, ditemukan '{nilai}'.") from exc


def baca_kamus_sentimen(path: str | Path = KAMUS_SENTIMEN_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File kamus sentimen tidak ditemukan: {path.name}")

    mtime = path.stat().st_mtime
    if KAMUS_CACHE["mtime"] == mtime and KAMUS_CACHE["data"] is not None:
        return KAMUS_CACHE["data"]

    kamus = {
        "kata_positif": {},
        "kata_negatif": {},
        "frasa_positif": {},
        "frasa_negatif": {},
    }
    label_per_teks = {}

    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        kolom_wajib = {"teks", "label", "jenis", "bobot"}
        if not reader.fieldnames or not kolom_wajib.issubset(set(reader.fieldnames)):
            raise ValueError("kamus_sentimen.csv harus memiliki kolom: teks,label,jenis,bobot")

        for nomor, row in enumerate(reader, start=2):
            teks = _bersihkan_teks(row.get("teks", ""))
            label = str(row.get("label", "")).lower().strip()
            jenis = str(row.get("jenis", "")).lower().strip()
            bobot = _baca_bobot(row.get("bobot"))

            if not teks:
                continue
            if label not in {"positif", "negatif"}:
                raise ValueError(f"Label kamus baris {nomor} harus positif atau negatif.")
            if jenis not in {"kata", "frasa"}:
                raise ValueError(f"Jenis kamus baris {nomor} harus kata atau frasa.")
            if bobot <= 0:
                raise ValueError(f"Bobot kamus baris {nomor} harus lebih dari 0.")
            if label_per_teks.get(teks, label) != label:
                raise ValueError(f"Teks kamus '{teks}' memiliki label positif dan negatif sekaligus.")

            label_per_teks[teks] = label
            kunci = f"{jenis}_{label}"
            kamus[kunci][teks] = bobot

    if not any(kamus.values()):
        raise ValueError("kamus_sentimen.csv belum memiliki data kamus yang valid.")

    KAMUS_CACHE["mtime"] = mtime
    KAMUS_CACHE["data"] = kamus
    return kamus


def hitung_skor(teks) -> float:
    if not isinstance(teks, str) or not teks.strip():
        return 0

    teks_bersih = _bersihkan_teks(teks)
    token = teks_bersih.split()
    skor = 0
    kamus = baca_kamus_sentimen()

    for frasa, bobot in kamus["frasa_positif"].items():
        if frasa in teks_bersih:
            skor += bobot

    for frasa, bobot in kamus["frasa_negatif"].items():
        if frasa in teks_bersih:
            skor -= bobot

    for kata in token:
        if kata in kamus["kata_positif"]:
            skor += kamus["kata_positif"][kata]
        elif kata in kamus["kata_negatif"]:
            skor -= kamus["kata_negatif"][kata]

    return skor


def tentukan_label(skor: float) -> str:
    if skor > 0:
        return "positif"
    if skor < 0:
        return "negatif"
    return "netral"


def prediksi_teks_tunggal(teks_input: str) -> str:
    return tentukan_label(hitung_skor(teks_input))


def jalankan_klasifikasi(
    input_path: str | Path = "data_sementara.csv",
    output_path: str | Path = "data_berlabel.csv",
) -> pd.DataFrame:
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"File {input_path.name} tidak ditemukan.")

    df = siapkan_dataframe(pd.read_csv(input_path))
    kolom_teks = pilih_kolom_teks(df)
    if kolom_teks is None:
        raise ValueError("Dataset harus memiliki kolom teks seperti full_text, text, atau text_clean.")

    df = df.dropna(subset=[kolom_teks]).copy()

    df["skor_sentimen"] = df[kolom_teks].apply(hitung_skor)
    df["label_sentimen"] = df["skor_sentimen"].apply(tentukan_label)

    df["label_otomatis"] = df["label_sentimen"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
