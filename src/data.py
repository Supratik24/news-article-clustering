"""Download, load and split the BBC News dataset."""
import os
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

URL = ("https://raw.githubusercontent.com/suraj-deshmukh/"
       "BBC-Dataset-News-Classification/master/dataset/dataset.csv")
PATH = os.path.join(os.path.dirname(__file__), "..", "data", "bbc.csv")
SEED = 42


def load_data(path=PATH):
    """Return (dataframe without exact duplicates, raw row count)."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("Downloading dataset...")
        urllib.request.urlretrieve(URL, path)
    df = pd.read_csv(path, encoding="latin-1").rename(columns={"news": "text", "type": "label"})
    raw_rows = len(df)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df["words"] = df.text.str.split().str.len()
    return df, raw_rows


def split_data(df):
    """Random 80/20 split. Not stratified, because that would use the labels."""
    return train_test_split(df, test_size=0.2, random_state=SEED)
