
# Employee Churn Prediction 🧠📉

[![Streamlit App](https://img.shields.io/badge/Live%20App-Streamlit-success)](https://antbap-employee-churn-prediction.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

This project predicts employee churn using an HR dataset and displays insights through a fully interactive [Streamlit dashboard](https://antbap-employee-churn-prediction.streamlit.app/). It applies machine learning models to forecast attrition risk and supports HR teams in making proactive decisions.

---

## 🚀 Live Demo

🔗 **Launch the app**:  
👉 [antbap-employee-churn-prediction.streamlit.app](https://antbap-employee-churn-prediction.streamlit.app/)

---

## 📂 Repository Overview

| File/Folder               | Description |
|--------------------------|-------------|
| `HR_Data.csv`            | Original HR dataset. |
| `HR_Data_engineered.csv` | Preprocessed and feature-engineered dataset. |
| `eda.ipynb`              | Exploratory Data Analysis (EDA) notebook. |
| `churn_model.ipynb`      | Model training, evaluation, and saving logic. |
| `model.pkl`              | Trained classification model used for predictions. |
| `churn_data.pkl`         | Cleaned dataset used in the Streamlit app. |
| `app.py`                 | Streamlit web app for churn prediction. |
| `insights.txt`           | Key findings from data analysis and model interpretation. |
| `requirements.txt`       | Python dependencies. |
| `testing.ipynb`          | Additional test scripts for validation and debugging. |
| `README.md`              | Project overview and instructions. |
| `LICENSE`                | MIT License. |

---

## 🧠 Features

- Clean UI with three key sections:  
  **Data Exploration**, **Predict Churn**, **Insights**
- Upload your own HR data (optional)
- Predict if an employee is at risk of leaving
- Visual insights into department-wise and salary-based churn
- Correlation and feature importance visuals

---

## 🛠️ Tech Stack

- **Python**
- **scikit-learn**
- **pandas / numpy**
- **Streamlit** for UI
- **Matplotlib / Seaborn** for visualizations
- **Jupyter Notebooks** for modeling & EDA

---

## 📦 Setup Instructions

1. Clone the repository:
   ```bash
   git clone https://github.com/AntBap23/Employee-Churn-Prediction.git
   cd Employee-Churn-Prediction


2. (Optional) Create a virtual environment:

   ```bash
   python3 -m venv venv
   source venv/bin/activate  # or venv\Scripts\activate on Windows
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the Streamlit app:

   ```bash
   streamlit run app.py
   ```

---

## 📊 Example Visuals

* Heatmaps for feature correlation
* Department-level churn breakdowns
* Predictive model output with class probability
* Churn by salary level, satisfaction, evaluation, and more

---

## 📬 Contact

**Anthony Baptiste**
📧 [AnthonyBaptiste00@gmail.com](mailto:AnthonyBaptiste00@gmail.com)
📍 Bolingbrook, IL
🔗 [LinkedIn](https://www.linkedin.com/in/anthony-baptiste-niustudent)

---

## 📝 License

This project is licensed under the [MIT License](./LICENSE).






