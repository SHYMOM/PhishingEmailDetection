import os
import sys
import json
import zipfile
import requests
import nltk
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NLTK_DATA_DIR = os.path.join(BASE_DIR, "models", "nltk_data")
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
ZENODO_DIR = os.path.join(RAW_DATA_DIR, "zenodo")

os.makedirs(NLTK_DATA_DIR, exist_ok=True)
os.makedirs(ZENODO_DIR, exist_ok=True)

# 1. Download NLTK data locally inside this project directory
print("=== 1. Downloading NLTK Corpora & Tokenizers ===")
nltk.data.path.insert(0, NLTK_DATA_DIR)
nltk_packages = [
    'vader_lexicon',
    'punkt',
    'punkt_tab',
    'averaged_perceptron_tagger',
    'averaged_perceptron_tagger_eng',
    'wordnet',
    'stopwords',
    'omw-1.4'
]

for pkg in nltk_packages:
    try:
        print(f"Downloading NLTK package: {pkg} -> {NLTK_DATA_DIR}...")
        nltk.download(pkg, download_dir=NLTK_DATA_DIR, quiet=True)
        print(f"  [OK] {pkg}")
    except Exception as e:
        print(f"  [Error] {pkg}: {e}")

# 2. Query and Download Zenodo 8339691 (Champa et al., 2024 curated datasets)
print("\n=== 2. Downloading Zenodo Datasets (Record 8339691) ===")
zenodo_url = "https://zenodo.org/api/records/8339691"
try:
    resp = requests.get(zenodo_url, timeout=30)
    if resp.status_code == 200:
        record = resp.json()
        files = record.get("files", [])
        print(f"Found {len(files)} file(s) in Zenodo record 8339691:")
        for item in files:
            filename = item.get("key")
            filesize = item.get("size", 0)
            download_url = item.get("links", {}).get("self")
            target_path = os.path.join(ZENODO_DIR, filename)
            print(f"- {filename} ({filesize / (1024*1024):.2f} MB)")
            
            if os.path.exists(target_path) and os.path.getsize(target_path) == filesize:
                print(f"  Already downloaded: {filename}")
            else:
                print(f"  Downloading {download_url}...")
                dl_resp = requests.get(download_url, stream=True, timeout=60)
                dl_resp.raise_for_status()
                with open(target_path, "wb") as f, tqdm(
                    desc=filename,
                    total=filesize,
                    unit='iB',
                    unit_scale=True,
                    unit_divisor=1024,
                ) as bar:
                    for chunk in dl_resp.iter_content(chunk_size=65536):
                        size = f.write(chunk)
                        bar.update(size)
                print(f"  Saved to {target_path}")
                
            # If it's a zip file, extract it
            if filename.endswith(".zip"):
                extract_folder = os.path.join(ZENODO_DIR, os.path.splitext(filename)[0])
                os.makedirs(extract_folder, exist_ok=True)
                print(f"  Extracting {filename} -> {extract_folder}...")
                with zipfile.ZipFile(target_path, 'r') as zip_ref:
                    zip_ref.extractall(extract_folder)
                print(f"  Extracted successfully.")
    else:
        print(f"Zenodo API returned status code {resp.status_code}: {resp.text}")
except Exception as e:
    print(f"Error accessing Zenodo: {e}")

# 3. PhishFuzzer Repository Info & Download helper
print("\n=== 3. PhishFuzzer Assets (Tóth et al., 2025) ===")
phishfuzzer_dir = os.path.join(RAW_DATA_DIR, "phishfuzzer")
os.makedirs(phishfuzzer_dir, exist_ok=True)
print(f"PhishFuzzer directory prepared at: {phishfuzzer_dir}")

print("\nAsset download process completed.")
