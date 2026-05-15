from pathlib import Path
from collections import Counter, defaultdict
import math
import random
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from utils_data import LABEL_ORDER, fig_to_base64, normalisasi_label, pilih_kolom_label, pilih_kolom_teks


SVM_EPOCH = 25
SVM_LEARNING_RATE = 0.05
SVM_REGULARISASI = 0.001


def _empty_result(pesan: str) -> dict:
    return {
        "akurasi_nb": 0,
        "akurasi_svm": 0,
        "hasil_nb": {"nama": "Naive Bayes", "akurasi": 0, "kolom_prediksi": "label_prediksi_nb"},
        "hasil_svm": {"nama": "SVM", "akurasi": 0, "kolom_prediksi": "label_prediksi_svm"},
        "grafik": "",
        "total_data": 0,
        "data_latih": 0,
        "data_uji": 0,
        "rasio_latih": 80,
        "rasio_uji": 20,
        "label_sumber": "-",
        "kolom_teks": "-",
        "pesan": pesan,
        "tabel_prediksi": [],
        "laporan_nb": {},
        "laporan_svm": {},
    }


def _tokenisasi(teks: str) -> list[str]:
    teks = str(teks).lower()
    token = re.findall(r"[a-zA-Z]+", teks)
    bigram = [f"{token[i]}_{token[i + 1]}" for i in range(len(token) - 1)]
    return token + bigram if token else ["teks_kosong"]


def _urutkan_label(labels) -> list[str]:
    label_unik = set(labels)
    label_utama = [label for label in LABEL_ORDER if label in label_unik]
    label_lain = sorted(label_unik - set(label_utama))
    return label_utama + label_lain


def _split_data_stratified(df: pd.DataFrame, kolom_label: str, rasio_uji: float) -> tuple[list[int], list[int]]:
    rng = random.Random(42)
    indeks_latih = []
    indeks_uji = []

    for _, grup in df.groupby(kolom_label):
        indeks = list(grup.index)
        rng.shuffle(indeks)

        jumlah_uji = int(round(len(indeks) * rasio_uji / 100))
        jumlah_uji = max(1, jumlah_uji)
        jumlah_uji = min(jumlah_uji, len(indeks) - 1)

        indeks_uji.extend(indeks[:jumlah_uji])
        indeks_latih.extend(indeks[jumlah_uji:])

    rng.shuffle(indeks_latih)
    rng.shuffle(indeks_uji)
    return indeks_latih, indeks_uji


def _hitung_akurasi(y_asli: list[str], y_prediksi: list[str]) -> float:
    if not y_asli:
        return 0
    benar = sum(1 for asli, prediksi in zip(y_asli, y_prediksi) if asli == prediksi)
    return benar / len(y_asli) * 100


def _buat_laporan(y_asli: list[str], y_prediksi: list[str]) -> dict:
    laporan = {}
    labels = _urutkan_label(y_asli + y_prediksi)

    for label in labels:
        tp = sum(1 for asli, prediksi in zip(y_asli, y_prediksi) if asli == label and prediksi == label)
        fp = sum(1 for asli, prediksi in zip(y_asli, y_prediksi) if asli != label and prediksi == label)
        fn = sum(1 for asli, prediksi in zip(y_asli, y_prediksi) if asli == label and prediksi != label)

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1_score = (2 * precision * recall / (precision + recall)) if precision + recall else 0
        support = sum(1 for asli in y_asli if asli == label)

        laporan[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1-score": round(f1_score, 4),
            "support": support,
        }

    laporan["accuracy"] = round(_hitung_akurasi(y_asli, y_prediksi) / 100, 4)
    return laporan


def _latih_naive_bayes(teks_latih: list[str], label_latih: list[str]) -> dict:
    labels = _urutkan_label(label_latih)
    jumlah_dokumen_label = Counter(label_latih)
    jumlah_kata_label = {label: Counter() for label in labels}
    total_kata_label = Counter()
    vocabulary = set()

    for teks, label in zip(teks_latih, label_latih):
        token = _tokenisasi(teks)
        vocabulary.update(token)
        jumlah_kata_label[label].update(token)
        total_kata_label[label] += len(token)

    return {
        "labels": labels,
        "jumlah_dokumen": len(label_latih),
        "jumlah_dokumen_label": jumlah_dokumen_label,
        "jumlah_kata_label": jumlah_kata_label,
        "total_kata_label": total_kata_label,
        "vocabulary": vocabulary,
    }


def _prediksi_naive_bayes(model: dict, teks: str) -> str:
    token_counter = Counter(_tokenisasi(teks))
    jumlah_label = len(model["labels"])
    ukuran_vocabulary = max(len(model["vocabulary"]), 1)
    skor_terbaik = -math.inf
    label_terbaik = model["labels"][0]

    for label in model["labels"]:
        prior = (model["jumlah_dokumen_label"][label] + 1) / (model["jumlah_dokumen"] + jumlah_label)
        skor = math.log(prior)
        penyebut = model["total_kata_label"][label] + ukuran_vocabulary

        for token, jumlah in token_counter.items():
            peluang_kata = (model["jumlah_kata_label"][label][token] + 1) / penyebut
            skor += jumlah * math.log(peluang_kata)

        if skor > skor_terbaik:
            skor_terbaik = skor
            label_terbaik = label

    return label_terbaik


def _hitung_idf(teks_latih: list[str]) -> dict:
    jumlah_dokumen = len(teks_latih)
    dokumen_per_token = Counter()

    for teks in teks_latih:
        dokumen_per_token.update(set(_tokenisasi(teks)))

    return {
        token: math.log((1 + jumlah_dokumen) / (1 + jumlah_dokumen_token)) + 1
        for token, jumlah_dokumen_token in dokumen_per_token.items()
    }


def _buat_vektor(teks: str, idf: dict) -> dict:
    token_counter = Counter(_tokenisasi(teks))
    total_token = sum(token_counter.values()) or 1
    return {
        token: (jumlah / total_token) * idf[token]
        for token, jumlah in token_counter.items()
        if token in idf
    }


def _dot(weight: dict, vektor: dict) -> float:
    return sum(weight.get(token, 0) * nilai for token, nilai in vektor.items())


def _latih_svm_manual(teks_latih: list[str], label_latih: list[str]) -> dict:
    labels = _urutkan_label(label_latih)
    idf = _hitung_idf(teks_latih)
    vektor_latih = [_buat_vektor(teks, idf) for teks in teks_latih]
    weights = {label: defaultdict(float) for label in labels}
    bias = {label: 0.0 for label in labels}
    rng = random.Random(42)

    for label_target in labels:
        urutan = list(range(len(vektor_latih)))

        for epoch in range(SVM_EPOCH):
            rng.shuffle(urutan)
            learning_rate = SVM_LEARNING_RATE / (1 + epoch * 0.05)

            for idx in urutan:
                vektor = vektor_latih[idx]
                y = 1 if label_latih[idx] == label_target else -1
                skor = _dot(weights[label_target], vektor) + bias[label_target]

                for token in vektor:
                    weights[label_target][token] *= 1 - (learning_rate * SVM_REGULARISASI)

                if y * skor < 1:
                    for token, nilai in vektor.items():
                        weights[label_target][token] += learning_rate * y * nilai
                    bias[label_target] += learning_rate * y

    return {"labels": labels, "idf": idf, "weights": weights, "bias": bias}


def _prediksi_svm_manual(model: dict, teks: str) -> str:
    vektor = _buat_vektor(teks, model["idf"])
    skor_label = {
        label: _dot(model["weights"][label], vektor) + model["bias"][label]
        for label in model["labels"]
    }
    return max(skor_label, key=skor_label.get)


def _buat_grafik(nb_accuracy: float, svm_accuracy: float) -> str:
    fig, ax = plt.subplots(figsize=(7, 4))
    algoritma = ["Naive Bayes", "SVM"]
    akurasi = [nb_accuracy, svm_accuracy]
    warna = ["#2563eb", "#dc2626"]
    bars = ax.bar(algoritma, akurasi, color=warna, width=0.55)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Akurasi (%)")
    ax.set_title("Perbandingan Akurasi Model")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for bar in bars:
        yval = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(yval + 2, 102),
            f"{yval:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    return fig_to_base64(fig)


def jalankan_komparasi(
    input_path: str | Path = "data_berlabel.csv",
    output_path: str | Path = "hasil_klasifikasi.csv",
    rasio_uji: int | float = 20,
) -> dict:
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        return _empty_result("File data_berlabel.csv belum ada.")

    df = pd.read_csv(input_path)
    kolom_teks = pilih_kolom_teks(df)
    kolom_label = pilih_kolom_label(df, ["label_pakar", "label_sentimen", "label_otomatis"], min_kelas=2)

    if kolom_teks is None:
        return _empty_result("Kolom teks tidak ditemukan.")
    if kolom_label is None:
        return _empty_result("Minimal perlu dua kelas label untuk melatih model.")

    df_model = df.copy()
    df_model[kolom_label] = df_model[kolom_label].apply(lambda nilai: normalisasi_label(nilai, default=""))
    df_model[kolom_teks] = df_model[kolom_teks].fillna("").astype(str).str.strip()
    df_model = df_model[(df_model[kolom_label] != "") & (df_model[kolom_teks] != "")]

    total_data = len(df_model)
    if total_data < 4:
        return _empty_result("Jumlah data terlalu sedikit untuk pembagian latih/uji.")

    jumlah_kelas = df_model[kolom_label].nunique()
    if jumlah_kelas < 2:
        return _empty_result("Variasi sentimen kurang. Model perlu minimal dua kelas.")

    min_per_kelas = df_model[kolom_label].value_counts().min()
    if min_per_kelas < 2:
        return _empty_result("Setiap kelas label perlu minimal dua data agar pembagian latih/uji stabil.")

    rasio_uji = max(10, min(float(rasio_uji), 50))
    idx_train, idx_test = _split_data_stratified(df_model, kolom_label, rasio_uji)
    df_latih = df_model.loc[idx_train]
    df_uji = df_model.loc[idx_test]

    teks_latih = df_latih[kolom_teks].astype(str).tolist()
    label_latih = df_latih[kolom_label].astype(str).tolist()
    teks_uji = df_uji[kolom_teks].astype(str).tolist()
    y_test = df_uji[kolom_label].astype(str).tolist()

    nb_model = _latih_naive_bayes(teks_latih, label_latih)
    nb_pred = [_prediksi_naive_bayes(nb_model, teks) for teks in teks_uji]
    nb_accuracy = _hitung_akurasi(y_test, nb_pred)

    svm_model = _latih_svm_manual(teks_latih, label_latih)
    svm_pred = [_prediksi_svm_manual(svm_model, teks) for teks in teks_uji]
    svm_accuracy = _hitung_akurasi(y_test, svm_pred)

    hasil_uji = df_model.loc[idx_test].copy()
    hasil_uji["label_prediksi_nb"] = nb_pred
    hasil_uji["label_prediksi_svm"] = svm_pred
    hasil_uji = hasil_uji.reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hasil_uji.to_csv(output_path, index=False)

    laporan_nb = _buat_laporan(y_test, nb_pred)
    laporan_svm = _buat_laporan(y_test, svm_pred)

    kolom_tabel_prioritas = [
        "username",
        "full_text",
        kolom_teks,
        "label_pakar",
        "label_otomatis",
        "label_sentimen",
        kolom_label,
        "label_prediksi_nb",
        "label_prediksi_svm",
    ]
    kolom_tabel = []
    for kolom in kolom_tabel_prioritas:
        if kolom in hasil_uji.columns and kolom not in kolom_tabel:
            kolom_tabel.append(kolom)
    tabel_prediksi = hasil_uji[kolom_tabel].head(100).to_dict(orient="records")

    return {
        "akurasi_nb": round(nb_accuracy, 2),
        "akurasi_svm": round(svm_accuracy, 2),
        "hasil_nb": {
            "nama": "Naive Bayes",
            "akurasi": round(nb_accuracy, 2),
            "kolom_prediksi": "label_prediksi_nb",
        },
        "hasil_svm": {
            "nama": "SVM",
            "akurasi": round(svm_accuracy, 2),
            "kolom_prediksi": "label_prediksi_svm",
        },
        "grafik": _buat_grafik(nb_accuracy, svm_accuracy),
        "total_data": total_data,
        "data_latih": int(len(idx_train)),
        "data_uji": int(len(idx_test)),
        "rasio_latih": round(len(idx_train) / total_data * 100, 2),
        "rasio_uji": round(len(idx_test) / total_data * 100, 2),
        "label_sumber": kolom_label,
        "kolom_teks": kolom_teks,
        "pesan": "",
        "tabel_prediksi": tabel_prediksi,
        "laporan_nb": laporan_nb,
        "laporan_svm": laporan_svm,
    }
