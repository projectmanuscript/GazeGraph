# Preprocessing

BIDS loading, Tobii-EEG clock alignment, filtering, bad-channel masking, and ICA cleaning.

| Script | Lines | Command |
| :--- | ---: | :--- |
| [`preprocess_eeg.py`](./preprocess_eeg.py) | 211 | `python3 -u 01_preprocessing/preprocess_eeg.py` |
| [`segments.py`](./segments.py) | 74 | `python3 -u 01_preprocessing/segments.py` |
| [`sync_clock.py`](./sync_clock.py) | 166 | `python3 -u 01_preprocessing/sync_clock.py` |
