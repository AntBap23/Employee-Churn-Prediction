# Employee Attrition HR Dashboard

This project turns an employee churn model into a Streamlit HR dashboard for exploring attrition trends, reviewing workforce risk, and scoring individual employee profiles.

## What’s Included

- `app.py`: Streamlit dashboard for HR analytics and churn prediction
- `HR_Data_engineered.csv`: engineered dataset used by the app
- `model.pkl`: trained churn prediction model
- `insights.txt`: model findings and recommendations shown in the final tab
- `requirements.txt`: Python dependencies
- `HR_Data.csv`: original source dataset kept for reference
- `eda.ipynb`: exploratory analysis notebook
- `churn_model.ipynb`: model training notebook
- `testing.ipynb`: validation and experimentation notebook

## Dashboard Sections

- `Overview`: executive KPIs, attrition snapshot, and salary risk summary
- `Workforce Analysis`: department risk, tenure patterns, and HR watchlist views
- `Retention Simulator`: employee-level churn scoring with likely risk drivers
- `Model & Findings`: model summary, headline metrics, and written findings

## Run Locally

1. Create and activate a virtual environment if you want an isolated setup.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the app:

```bash
streamlit run app.py
```

## Notes

- The app currently reads from `HR_Data_engineered.csv`, `model.pkl`, and `insights.txt`.
- The notebooks are retained for analysis and training history, but they are not required to run the dashboard.

## License

This project is licensed under the [MIT License](./LICENSE).
