# Cherry Blossom Bloom Forecaster
A computer vision and meteorological forecasting system that classifies cherry blossom bloom stages from photos and predicts peak bloom timing using weather data and growing degree days.

---

## The Problem
Cherry blossom season is one of the most anticipated natural events of the year, but it's also one of the hardest to time. Forecasts are broad and regional, and by the time most people check, peak bloom has already passed. I wanted something that could look at a specific tree, tell you exactly what stage it's at, and predict when it'll hit peak — not based on a regional average, but based on real temperature accumulation data for that location.

---

## How It Works
Upload a photo of a cherry blossom tree. The backend runs it through a fine-tuned ResNet-18 classifier to identify the current bloom stage and confidence score. From there, a Growing Degree Days (GDD) engine pulls live and forecast temperature data from the weather API, accumulates heat units from a base threshold temperature, and cross-references historical bloom records to output a predicted peak bloom date and full progression timeline.

The goal is to eventually support a mobile-first flow where you can point your camera at any cherry blossom tree and get a live forecast on the spot.

---

## Features
- Classifies cherry blossom photos into 1 of 6 bloom stages with a confidence score
- Predicts peak bloom date using Growing Degree Days (GDD) modeling
- Integrates live weather API for real-time and forecast temperature data
- Cross-references historical bloom records for location-aware predictions
- Outputs a full bloom progression timeline with predicted next stage and days to peak

---

## Planned Frontend
The frontend will be a clean React app with two views:

**Upload View**
- Drag-and-drop or click-to-upload photo input
- Location input with auto-detect via browser geolocation
- Single analyse button

**Results View**
- Current bloom stage label with a visual illustration of that stage
- Confidence score displayed as a progress bar
- Forecast card showing predicted peak bloom date and days remaining
- Horizontal bloom progression timeline with the current stage highlighted and peak marked
- GDD accumulation curve chart showing temperature trend toward peak
- Export button to save the result as a shareable image

---

## Bloom Stages

| Stage | Description |
|---|---|
| Green Bud | Dormant, no visible flower growth |
| Peduncles Extend | Flower stalks beginning to emerge |
| Florets Visible | Individual flower buds separating |
| Florets Extend | Buds fully extended, not yet open |
| Fluffy White | Flowers opening, soft white appearance |
| Peak Bloom | 70%+ flowers fully open |

---

## Tech Stack

**Backend**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

**Frontend (planned)**

![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![Vite](https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white)
![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white)

---

## Running Locally

### Prerequisites
- Python 3.10+
- Node.js 18+

### 1. Clone the repo
```bash
git clone https://github.com/your-username/cherry-blossom-forecaster.git
cd cherry-blossom-forecaster
```

### 2. Backend
```bash
pip install torch torchvision flask flask-cors pillow
python app.py
```

### 3. Train your own model (optional)
Organize your dataset as:
dataset/
├── green_bud/
├── peduncles_extend/
├── florets_visible/
├── florets_extend/
├── fluffy_white/
└── peak_bloom/
Then run:
```bash
python train.py
# Trains for 15 epochs with 80/20 split, saves to blossom_stage_model.pth
```

### 4. Frontend (coming soon)
```bash
cd blossom-frontend
npm install
npm run dev
```

The backend runs at `http://localhost:5000`. The frontend will run at `http://localhost:5173`.

> A live demo is coming soon.

---

## License
MIT
