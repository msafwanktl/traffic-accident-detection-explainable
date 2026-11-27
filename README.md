# Explainable Real-Time Traffic Accident Detection and Emergency Response

Extends the TAERM base paper (YOLOv9).

## What it does
- Detects accidents in video: normal_traffic, trivial_accident, medium_accident, severe_accident
- Temporal verification: alert only when enough detections occur inside a time window (WINDOW 15, MIN_HITS 8)
- Risk alerts before a crash: wrong-way driving, overspeed, near-miss
- Post-accident response: incident log (CSV), nearest hospitals (JIPMER, PIMS), Telegram alert with image
- Explainability: Grad-CAM shows where the model looked
- Streamlit dashboard

## Results (14 evaluation clips: 6 crash, 8 normal)
| Model | Crashes detected | False alerts | Avg delay |
|-------|------------------|--------------|-----------|
| [model] | [X]/6 | [X] | [X] s |

Test set: mAP50 [X], mAP50-95 [X].

## Tech stack
Python, YOLOv9 (Ultralytics), OpenCV, PyTorch, Streamlit, Telegram Bot API

## How to run
1. `pip install -r requirements.txt`
2. Create `.env` with `TELEGRAM_BOT_TOKEN=...` and `TELEGRAM_CHAT_ID=...`
3. Download `best.pt` from Releases, place in project root
4. `python main.py`

## Dataset
TAERM dataset from Kaggle. Credit original authors. Follow its licence.

## Limitations
- Wrong-way detection needs per-lane direction set for each camera
- False alerts rise on night highway footage
- Tested on a small clip set

## Future work
Home CCTV and other domains, more diverse training data.
