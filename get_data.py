"""
Rebuild the datasets from the raw corpora in data/raw.

    python get_data.py                 # offline: rebuild CSVs from data/raw
    python download_sources.py         # (optional) re-download the raw corpora
"""
import lid_data

if __name__ == "__main__":
    lid_data.main()
