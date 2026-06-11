# Sakura Bloom Forecaster
A computer vision and meteorological forecasting system that classifies cherry blossom bloom stages from photos and predicts peak bloom timing using weather data and growing degree days.

---

## The Problem
Sakura bloom time is one of the more anticipated events of the year. Unfortunately, bloom forecasts are general and regional. Usually, once people get around to checking the forecast, they have missed peak flower bloom already. For my project, I wanted a system that would be able to examine a tree in a certain location, determine its growth stage, and predict when it reaches peak flower bloom based on actual local data.

---

## How It Works
Upload an image of the cherry blossom tree, preferable a close up of a branch, and the backend applies a ResNet-18 model that is fine-tuned for bloom stage recognition and confidence scores. Then, based on the information collected, the Growing Degree Days (GDD) component uses live temperature data from the weather API, calculates accumulated heat units starting from a certain base temperature, and compares historical information to generate a bloom date prediction.

Ideally, the ultimate goal will be to develop a mobile first experience allowing users to point their phone at a cherry blossom tree and get real-time predictions.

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
