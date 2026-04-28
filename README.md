# 🌱 SoilSense: A Data-Driven IoT Advisory System for Phased Sustainable Farming

> A professional Streamlit dashboard that uses real-world IoT sensor data and
> machine learning to guide farmers through a structured, data-backed transition
> from chemical-intensive farming to 100% organic practice.

---

## 🚀 Live Demo

Deploy instantly on **Streamlit Cloud** → [streamlit.io/cloud](https://streamlit.io/cloud)

---

## 📌 Features

| Feature | Description |
|---|---|
| 📂 Dataset Upload | Upload any SoilSense-compatible `.xlsx` file |
| 📋 Data Preview | First 10 rows + full descriptive statistics |
| 🧪 Soil Health Score | Rule-based 0–100 score from 5 key soil parameters |
| 🤖 ML Models | 3 Random Forest regressors (Chemical, Organic, Yield) |
| 🔮 Recommendations | Real-time predictions from sidebar user inputs |
| 📊 Visualisations | Nitrogen trend, fertiliser bar chart, scatter plots, heatmap |
| 🗓 Roadmap | 6-week phased Chemical → Organic transition plan |
| ⬇️ Download | Export predictions as CSV |

---

## 🗂 Project Structure

```
soilsense_app/
│
├── streamlit_app.py          # Main application code
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
│
└── data/
    └── RealWorld_SoilSense_5000_dataset.xlsx   # Sample dataset (upload in app)
```

---

## ⚙️ Installation & Local Run

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/soilsense-dashboard.git
cd soilsense-dashboard
```

### 2. (Optional) Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run streamlit_app.py
```

The app opens automatically at **http://localhost:8501**

---

## 🌐 Deploy to Streamlit Cloud

1. Push this repository to GitHub (public repo).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repo, branch, and set `streamlit_app.py` as the main file.
4. Click **Deploy** — your app is live in ~2 minutes!

---

## 📊 Dataset Schema

| Column | Type | Description |
|---|---|---|
| `Date` | datetime | Sensor reading date |
| `Field_ID` | int | Unique field identifier (100–120) |
| `Crop_Type` | str | Wheat / Rice / Maize / Potato / Sugarcane |
| `Soil_Type` | str | Clay / Loamy / Sandy |
| `Nitrogen` | int | Soil nitrogen (mg/kg) |
| `Phosphorus` | int | Soil phosphorus (mg/kg) |
| `Potassium` | int | Soil potassium (mg/kg) |
| `Moisture` | int | Soil moisture (%) |
| `Temperature` | int | Air temperature (°C) |
| `Humidity` | int | Relative humidity (%) |
| `Rainfall_mm` | int | Rainfall in mm |
| `pH` | float | Soil pH |
| `Growth_Stage` | str | Seedling / Vegetative / Flowering / Harvest |
| `Yield_Target_ton_per_hectare` | float | Target yield (t/ha) |
| `Recommended_Chemical_kg` | int | Recommended chemical fertiliser (kg) |
| `Recommended_Organic_kg` | int | Recommended organic fertiliser (kg) |

---

## 🧪 Soil Health Score Formula

Each of the 5 parameters contributes **up to 20 points**:

| Parameter | Ideal Range | Max Points |
|---|---|---|
| Nitrogen | 40 – 100 mg/kg | 20 |
| Phosphorus | 20 – 60 mg/kg | 20 |
| Potassium | 20 – 60 mg/kg | 20 |
| Moisture | 40 – 80 % | 20 |
| pH | 6.0 – 7.5 | 20 |

Partial credit is awarded for near-range values. **Total = 0–100.**

---

## 🤖 Machine Learning

- **Algorithm:** `RandomForestRegressor` (scikit-learn)
- **Estimators:** 120 trees
- **Split:** 80% training / 20% testing
- **Metric:** R² score
- **Targets:**
  - `Recommended_Chemical_kg`
  - `Recommended_Organic_kg`
  - `Yield_Target_ton_per_hectare`

---

## 🗓 6-Week Transition Roadmap

| Week | Chemical | Organic |
|---|---|---|
| 1 | 100% | 0% |
| 2 | 80%  | 20% |
| 3 | 60%  | 40% |
| 4 | 40%  | 60% |
| 5 | 20%  | 80% |
| 6 | 0%   | 100% |

Quantities are personalised using ML prediction results.

---

## 🛠 Tech Stack

- **Frontend / UI:** Streamlit
- **Data Processing:** pandas, NumPy
- **Machine Learning:** scikit-learn
- **Visualisations:** Plotly
- **File Handling:** openpyxl

---

## 👩‍💻 Academic / Hackathon Use

This project is designed as a complete end-to-end IoT + ML showcase suitable for:
- University data science projects
- Agricultural hackathons
- Smart farming demonstrations
- Sustainable agriculture research portfolios

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

*Made with ❤️ for sustainable farming.*
