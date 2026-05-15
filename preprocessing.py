import re
import pandas as pd

from utils_data import cari_kolom


kamus_alay = {
    "yg": "yang", "dgn": "dengan", "bgmn": "bagaimana",
    "tdk": "tidak", "gak": "tidak", "ga": "tidak", "g": "tidak",
    "jg": "juga", "kalo": "kalau", "sampe": "sampai",
    "bgt": "banget", "udh": "sudah", "sdh": "sudah",
    "tp": "tapi", "dlm": "dalam", "utk": "untuk",
    "sy": "saya", "aku": "saya", "gue": "saya", "gw": "saya"
}

daftar_stopword = [
    "yang", "di", "ke", "dari", "pada", "dalam", "untuk", 
    "dengan", "dan", "atau", "ini", "itu", "juga", "sudah", 
    "saya", "dia", "mereka", "kita", "kami", "adalah", "sebuah"
]

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def normalize_text(text):
    words = text.split()
    normalized_words = [kamus_alay.get(word, word) for word in words]
    return ' '.join(normalized_words)


def remove_stopwords(text):
    words = text.split()
    filtered_words = [word for word in words if word not in daftar_stopword]
    return ' '.join(filtered_words)


def stem_text_manual(text):
    words = text.split()
    stemmed_words = []
    
    for word in words:
        word = re.sub(r'(lah|kah|nya|ku|mu)$', '', word)
        word = re.sub(r'^(me|di|pe|ter|ke)', '', word)
        word = re.sub(r'(kan|i)$', '', word)
        stemmed_words.append(word)
        
    return ' '.join(stemmed_words)


def bersihkan_semua_data(df):
    kolom_target = cari_kolom(df, ["full_text", "text", "tweet", "content", "full_text_bersih"])
    
    if not kolom_target:
        raise ValueError("Gagal! Dataset tidak memiliki kolom 'full_text' atau 'text'.")

    df['text_clean'] = df[kolom_target].apply(clean_text)
    df['text_normal'] = df['text_clean'].apply(normalize_text)
    df['text_stopword'] = df['text_normal'].apply(remove_stopwords)
    df['text_stemmed'] = df['text_stopword'].apply(stem_text_manual)
    
    if 'username' not in df.columns:
        df['username'] = 'Anonim'
        
    if 'full_text' not in df.columns:
        df['full_text'] = df[kolom_target]

    return df
