# Employee Attrition — HR Analytics & Risk Dashboard

A Streamlit dashboard that connects workforce analysis to employee attrition modeling. Users can explore department, tenure, and salary patterns, score an example employee profile, and inspect recorded model findings.

## Analytical value

The project connects a predictive model to an understandable HR workflow: identify risk patterns, examine contributing characteristics, and use the output to guide further investigation.

The [recorded findings](insights.txt) report a Random Forest test accuracy of 98.93%, recall of 97.15%, and ROC-AUC of 0.9963 using 25 selected features. These are historical dataset results; they have not been independently rerun for this README and do not establish performance on a new workforce.

## Review the implementation

Start with [the dashboard](app.py), [training notebook](churn_model.ipynb), and [findings](insights.txt). The app uses an included model artifact rather than retraining on every launch.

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

## Interpretation limits

Feature associations and risk predictions are not evidence that changing a feature will prevent attrition. Validate leakage, population fit, calibration, and subgroup performance before using a model for employment decisions. The simulator illustrates prediction behavior, rather than a measured causal retention effect.

## License

This project is licensed under the [MIT License](./LICENSE).
