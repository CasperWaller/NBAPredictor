# NBA Predictor — Web App

A full-stack web application for running NBA game predictions through the trained ML model.

## Prerequisites

- Python 3.9+ (backend)
- Node.js 18+ (frontend)
- A trained model in `models/` (run `python main.py --mode train` from the project root)
- Processed features in `data/processed/features.csv` (run `python main.py --mode preprocess`)

---

## Backend (FastAPI)

```bash
cd web/backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

The API will be available at **http://localhost:8000**.

Interactive docs: http://localhost:8000/docs

### Environment variables (`web/backend/.env`)

| Variable | Default | Description |
|---|---|---|
| `AUTH_USERNAME` | `admin` | Login username |
| `AUTH_PASSWORD` | `nba2026` | Login password |
| `SECRET_KEY` | *(change this)* | JWT signing key |
| `ODDS_API_KEY` | *(optional)* | The Odds API key for live spreads |

### API endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | No | Service + model status |
| `POST` | `/auth/login` | No | Returns JWT token |
| `GET` | `/auth/me` | Yes | Current user info |
| `GET` | `/teams` | No | All 30 NBA teams |
| `POST` | `/predict` | Yes | Run game prediction |

---

## Frontend (React + Vite)

```bash
cd web/frontend
npm install
npm run dev
```

The app will be available at **http://localhost:5173**.

---

## Default login

| Field | Value |
|---|---|
| Username | `admin` |
| Password | `nba2026` |

---

## How it works

1. The frontend sends a `POST /predict` request with `{home_team, away_team, is_playoff, spread}`
2. The backend loads the trained model from `models/calibrated_ensemble.pkl` (falls back to `ensemble.pkl` → `best_model.pkl`)
3. It reads the latest team rolling stats from `data/processed/features.csv`
4. Builds the full feature vector (matching `FEATURE_COLS` from `src/model.py`)
5. Runs `model.predict_proba()` and returns win probabilities + predicted winner

---

## Live Vegas Odds (Optional)

To enable live spread data for predictions:

1. Sign up for a free API key at https://the-odds-api.com (500 requests/month free, no credit card required)
2. Add to `web/backend/.env`:
   ```
   ODDS_API_KEY=your_api_key_here
   ```
3. Restart the backend

Once configured, the app will:
- Display Vegas spreads next to home teams in the game cards
- Automatically use live spreads for predictions when no manual spread is provided
- Cache odds for 5 minutes to conserve your API quota

---

## Tech stack

| Layer | Technology |
|---|---|
| Backend | FastAPI, python-jose, joblib, pandas, scikit-learn |
| Frontend | React 18, Vite, TypeScript, Tailwind CSS, Framer Motion, Axios |
| ML | Calibrated ensemble (LR + LGBM + XGB + CatBoost + MLP) |
| Live Odds | The Odds API (optional) |
