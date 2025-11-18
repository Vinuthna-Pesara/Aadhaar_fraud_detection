# utils.py

import pandas as pd
import os

def append_log(entry, log_file="logs.csv"):
    df = pd.DataFrame([entry])
    if os.path.exists(log_file):
        df_existing = pd.read_csv(log_file)
        df = pd.concat([df_existing, df], ignore_index=True)
    df.to_csv(log_file, index=False)

def read_logs(log_file="logs.csv"):
    if os.path.exists(log_file):
        return pd.read_csv(log_file)
    else:
        return pd.DataFrame()
def save_bytes_to_file(file_bytes, folder="uploads", filename="temp_file.jpg"):
    """
    Save bytes to a file inside the specified folder.
    Returns the full path to the saved file.
    """
    if not os.path.exists(folder):
        os.makedirs(folder)
    file_path = os.path.join(folder, filename)
    with open(file_path, "wb") as f:
        f.write(file_bytes)
    return file_path