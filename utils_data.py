from pathlib import Path
import base64
import io

import pandas as pd


LABEL_ORDER = ["positif", "netral", "negatif"]
KANDIDAT_KOLOM_TEKS = [
    "text_clean",
    "text_stopword",
    "text_stemmed",
    "full_text_bersih",
    "full_text",
    "text",
    "tweet",
    "content",
]


def baca_csv_fleksibel(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    percobaan = [
        {"encoding": "utf-8"},
        {"encoding": "utf-8-sig"},
        {"sep": ";", "encoding": "utf-8"},
        {"sep": ";", "encoding": "utf-8-sig"},
        {"encoding": "latin1"},
        {"sep": ";", "encoding": "latin1"},
    ]

    error_terakhir = None
    for opsi in percobaan:
        try:
            df = pd.read_csv(path, **opsi)
            if len(df.columns) == 1 and opsi.get("sep") != ";":
                continue
            return df
        except Exception as exc:  # pragma: no cover
            error_terakhir = exc

    raise ValueError(f"Gagal membaca CSV {path.name}: {error_terakhir}")


def ambil_tabel(path: str | Path, limit: int = 20) -> tuple[list[dict], list[str]]:
    path = Path(path)
    if not path.exists():
        return [], []
    df = baca_csv_fleksibel(path).fillna("")
    return df.head(limit).to_dict(orient="records"), df.columns.tolist()


def cari_kolom(df: pd.DataFrame, kandidat: list[str]) -> str | None:
    kolom_map = {str(kolom).lower().strip(): kolom for kolom in df.columns}
    for nama in kandidat:
        if nama in kolom_map:
            return kolom_map[nama]
    return None


def pilih_kolom_teks(df: pd.DataFrame, kandidat: list[str] | None = None) -> str | None:
    return cari_kolom(df, kandidat or KANDIDAT_KOLOM_TEKS)


def normalisasi_label(nilai, default: str = "netral") -> str:
    label = str(nilai).lower().strip()
    return label if label in LABEL_ORDER else default


def pilih_kolom_label(
    df: pd.DataFrame,
    kandidat: list[str] | None = None,
    min_kelas: int = 1,
) -> str | None:
    kandidat = kandidat or ["label_pakar", "label_sentimen", "label_otomatis"]
    for kolom in kandidat:
        if kolom not in df.columns:
            continue

        label_bersih = df[kolom].apply(lambda nilai: normalisasi_label(nilai, default=""))
        label_valid = label_bersih[label_bersih != ""]
        if len(label_valid) > 0 and label_valid.nunique() >= min_kelas:
            df[kolom] = label_bersih
            return kolom

    return None


def siapkan_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(kolom).strip() for kolom in df.columns]
    kolom_teks = pilih_kolom_teks(
        df,
        ["full_text_bersih", "full_text", "text_clean", "text", "tweet", "content"],
    )

    if kolom_teks is None:
        raise ValueError("Dataset harus memiliki kolom teks seperti full_text, text, atau text_clean.")

    if "full_text" not in df.columns:
        df["full_text"] = df[kolom_teks].astype(str)

    if "full_text_bersih" not in df.columns:
        df["full_text_bersih"] = df[kolom_teks].astype(str)

    if "username" not in df.columns:
        df["username"] = "Anonim"

    return df


def fig_to_base64(fig) -> str:
    import matplotlib.pyplot as plt

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=120)
    buffer.seek(0)
    img_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
    plt.close(fig)
    return img_str
