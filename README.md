# 🧠 SmartSenseAI

SmartSenseAI is an AI-powered stress prediction and wellness recommendation system developed using Machine Learning, FastAPI, and Streamlit.

The application analyzes user wellness metrics and predicts stress levels using a trained Machine Learning model. It also provides personalized wellness recommendations and an interactive chatbot interface for mental wellness support.

---

# 🚀 Features

- 🔮 AI-based Stress Level Prediction
- 📊 Interactive Dashboard & Analytics
- 🤖 Mental Wellness Chatbot
- 💡 Personalized Wellness Recommendations
- ⚡ FastAPI Backend Integration
- 🎨 Modern Streamlit Frontend
- 📈 Confidence Score & Probability Visualization
- 🧠 Machine Learning Model using Scikit-learn

---

# 🛠️ Technologies Used

## Frontend
- Streamlit
- Plotly
- HTML/CSS Styling

## Backend
- FastAPI
- Uvicorn
- Pydantic

## Machine Learning
- Scikit-learn
- Pandas
- NumPy
- Joblib

---

# 📂 Project Structure

SmartSenseAI/
│
├── backend/
├── frontend/
├── ml/
├── models/
├── data/
├── notebooks/
│
├── requirements.txt
├── README.md
└── .gitignore

---

# ⚙️ Installation

## 1️⃣ Clone Repository

```bash
git clone https://github.com/gagandeep-kaur-05/SmartSenseAI.git
cd SmartSenseAI
````

---

2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running The Project

## Start FastAPI Backend

Open terminal inside backend folder:

```bash
cd backend
uvicorn app:app --reload
```

Backend runs at:

```text
http://127.0.0.1:8000
```

---

## Start Streamlit Frontend

Open another terminal:

```bash
cd frontend
streamlit run app.py
```

Frontend runs at:

```text
http://localhost:8501
```

---

# 🧪 Machine Learning Model

The project uses a supervised Machine Learning model trained on a stress level dataset to classify stress into:

* 🟢 Low Stress
* 🟡 Moderate Stress
* 🔴 High Stress

The model is saved as:

```text
models/stress_model.pkl
```

---

# 📊 Dataset

Dataset used:

```text
StressLevelDataset.csv
```

Features include:

* Anxiety Level
* Self Esteem
* Depression
* Sleep Quality
* Study Load
* Career Concerns
* Social Support
* Peer Pressure
* Bullying
* Mental Health History

---

# 🔮 Future Enhancements

* User Authentication System
* User Prediction History
* Real-time Chatbot AI
* Advanced Deep Learning Models

---

# 👨‍💻 Team Members

* Tanvi — Machine Learning & Model Training
* Gagandeep Kaur — Data Analysis, Documentation & Presentation
* Sreehas — Frontend Development & UI/UX
* Tejaswini — Backend Development & API Integration

---

# 📜 License

This project is developed for educational and academic purposes.
