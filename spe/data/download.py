import os
import urllib.request

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

URLS = {
    "ETTh1.csv": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
    "ETTm1.csv": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv",
    "electricity.csv": "https://raw.githubusercontent.com/thuml/Autoformer/main/dataset/electricity.csv",
    "weather.csv": "https://raw.githubusercontent.com/thuml/Autoformer/main/dataset/weather.csv",
}

BACKUP_URLS = {
    "ETTh1.csv": "https://raw.githubusercontent.com/thuml/Autoformer/main/dataset/ETT-small/ETTh1.csv",
    "ETTm1.csv": "https://raw.githubusercontent.com/thuml/Autoformer/main/dataset/ETT-small/ETTm1.csv",
}


def download_file(url, dest):
    try:
        print(f"  Downloading {url} ...")
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception as e:
        print(f"  Failed: {e}")
        return False


def download_datasets():
    os.makedirs(DATA_DIR, exist_ok=True)
    for fname, url in URLS.items():
        dest = os.path.join(DATA_DIR, fname)
        if os.path.exists(dest) and os.path.getsize(dest) > 1000:
            print(f"[OK] {fname} exists")
            continue
        print(f"[DOWNLOAD] {fname}")
        if not download_file(url, dest):
            backup = BACKUP_URLS.get(fname)
            if backup:
                download_file(backup, dest)


if __name__ == "__main__":
    download_datasets()
