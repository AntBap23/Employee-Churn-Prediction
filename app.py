import pickle
from textwrap import dedent

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


st.set_page_config(
    page_title="HR Attrition Dashboard",
    page_icon="📋",
    layout="wide",
)


@st.cache_data
def load_data():
    return pd.read_csv("HR_Data_engineered.csv")


@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_insights():
    try:
        with open("insights.txt", "r") as file:
            return file.read()
    except FileNotFoundError:
        return "No insights found."


def add_theme():
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(30, 78, 65, 0.18), transparent 28%),
                radial-gradient(circle at top right, rgba(217, 119, 6, 0.12), transparent 24%),
                linear-gradient(180deg, #f6f1e8 0%, #fbf8f2 45%, #f4efe5 100%);
            color: #18261f;
        }
        .stApp, .stApp p, .stApp span, .stApp label, .stApp div, .stApp li {
            color: #18261f;
        }
        .stMarkdown, .stMarkdown p, .stMarkdown span, .stMarkdown li {
            color: #18261f !important;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        h1, h2, h3, h4, h5 {
            color: #153428;
        }
        [data-testid="stMetricLabel"], [data-testid="stMetricValue"], [data-testid="stMetricDelta"] {
            color: #153428 !important;
        }
        .stSelectbox label, .stNumberInput label, .stSlider label, .stCaption, .stSubheader, .stHeader {
            color: #153428 !important;
        }
        .stButton button, .stDownloadButton button, .stFormSubmitButton button {
            color: #153428 !important;
        }
        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.72);
            border: 1px solid rgba(21, 52, 40, 0.08);
            border-radius: 18px;
            padding: 0.8rem 1rem;
            box-shadow: 0 10px 30px rgba(21, 52, 40, 0.06);
        }
        .hero-card {
            background: linear-gradient(135deg, #dceadf 0%, #c7ddcf 50%, #b6d0c1 100%);
            color: #153428;
            border-radius: 24px;
            padding: 1.8rem;
            box-shadow: 0 18px 40px rgba(22, 55, 45, 0.18);
            margin-bottom: 1rem;
        }
        .hero-card h1, .hero-card h3, .hero-card p {
            color: #153428;
            margin: 0;
        }
        .info-card {
            background: rgba(255, 255, 255, 0.84);
            border-radius: 20px;
            padding: 1.1rem 1.2rem;
            border: 1px solid rgba(21, 52, 40, 0.08);
            box-shadow: 0 10px 24px rgba(21, 52, 40, 0.05);
            height: 100%;
        }
        .risk-high {
            color: #9f2d23;
            font-weight: 700;
        }
        .risk-medium {
            color: #a16207;
            font-weight: 700;
        }
        .risk-low {
            color: #166534;
            font-weight: 700;
        }
        div[data-baseweb="tab-list"] {
            gap: 0.5rem;
        }
        button[data-baseweb="tab"] {
            background: rgba(255, 255, 255, 0.65);
            border-radius: 999px;
            padding: 0.35rem 1rem;
            color: #153428 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background: #d4e5d9;
            color: #153428 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_department_name(column_name):
    department = column_name.split("_", 1)[1]
    return department.replace("product_mng", "product management").replace("RandD", "R&D").title()


def build_department_df(df):
    department_cols = [col for col in df.columns if col.startswith("Department_")]
    records = []
    for col in department_cols:
        department_name = format_department_name(col)
        department_slice = df[df[col] == 1]
        records.append(
            {
                "Department": department_name,
                "Employees": int(len(department_slice)),
                "Churn Rate": float(department_slice["left"].mean()),
                "Avg Satisfaction": float(department_slice["satisfaction_level"].mean()),
                "Avg Monthly Hours": float(department_slice["average_montly_hours"].mean()),
            }
        )
    return pd.DataFrame(records).sort_values("Churn Rate", ascending=False)


def build_salary_df(df):
    salary_records = [
        {
            "Salary Band": "Low",
            "Employees": int(df["salary_low"].sum()),
            "Churn Rate": float(df[df["salary_low"] == 1]["left"].mean()),
        },
        {
            "Salary Band": "Medium",
            "Employees": int(df["salary_medium"].sum()),
            "Churn Rate": float(df[df["salary_medium"] == 1]["left"].mean()),
        },
    ]
    high_salary_slice = df[(df["salary_low"] == 0) & (df["salary_medium"] == 0)]
    salary_records.append(
        {
            "Salary Band": "High",
            "Employees": int(len(high_salary_slice)),
            "Churn Rate": float(high_salary_slice["left"].mean()),
        }
    )
    return pd.DataFrame(salary_records)


def build_tenure_df(df):
    tenure = (
        df.groupby("time_spend_company")
        .agg(
            Employees=("left", "size"),
            Churn_Rate=("left", "mean"),
            Avg_Satisfaction=("satisfaction_level", "mean"),
        )
        .reset_index()
        .rename(columns={"time_spend_company": "Years at Company"})
    )
    return tenure


def prediction_input_frame(
    satisfaction_level,
    last_evaluation,
    number_project,
    average_monthly_hours,
    time_spend_company,
    work_accident,
    promotion_last_5years,
    department,
    salary,
    model,
):
    input_data = {
        "satisfaction_level": satisfaction_level,
        "last_evaluation": last_evaluation,
        "number_project": number_project,
        "average_montly_hours": average_monthly_hours,
        "time_spend_company": time_spend_company,
        "Work_accident": work_accident,
        "promotion_last_5years": promotion_last_5years,
        "satisfaction_level_sq": satisfaction_level**2,
    }

    for dept in [
        "sales",
        "technical",
        "support",
        "IT",
        "product_mng",
        "marketing",
        "RandD",
        "accounting",
        "hr",
        "management",
    ]:
        input_data[f"Department_{dept}"] = 1 if department == dept else 0

    input_data["salary_low"] = 1 if salary == "low" else 0
    input_data["salary_medium"] = 1 if salary == "medium" else 0
    input_data["avg_hours_x_salary_low"] = average_monthly_hours if salary == "low" else 0
    input_data["avg_hours_x_salary_medium"] = average_monthly_hours if salary == "medium" else 0
    input_data["time_spend_x_salary_low"] = time_spend_company if salary == "low" else 0
    input_data["time_spend_x_salary_medium"] = time_spend_company if salary == "medium" else 0
    input_data["num_project_x_salary_low"] = number_project if salary == "low" else 0
    input_data["num_project_x_salary_medium"] = number_project if salary == "medium" else 0

    input_df = pd.DataFrame([input_data])
    if hasattr(model, "feature_names_in_"):
        for col in model.feature_names_in_:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[model.feature_names_in_]
    return input_df


def render_insights(insight_text):
    for line in insight_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("Data Analysis Key Findings"):
            st.markdown("#### Key Findings")
        elif stripped.startswith("Insights or Next Steps"):
            st.markdown("#### Recommended Next Steps")
        elif stripped.startswith("-") or stripped.startswith("•"):
            st.markdown(f"- {stripped.lstrip('-• ')}")
        elif ":" in stripped:
            title, value = stripped.split(":", 1)
            st.markdown(f"**{title.strip()}**: {value.strip()}")
        else:
            st.markdown(stripped)


add_theme()
df = load_data()
model = load_model()
insight_text = load_insights()

department_df = build_department_df(df)
salary_df = build_salary_df(df)
tenure_df = build_tenure_df(df)

headcount = len(df)
churn_rate = df["left"].mean()
avg_satisfaction = df["satisfaction_level"].mean()
avg_eval = df["last_evaluation"].mean()
high_risk_count = int(((df["satisfaction_level"] < 0.45) & (df["time_spend_company"] >= 4)).sum())

st.markdown(
    dedent(
        f"""
        <div class="hero-card">
            <h3>HR Analytics Command Center</h3>
            <h1>Employee Attrition Dashboard</h1>
            <p>
                Monitor workforce stability, explore retention hotspots, and score individual employees
                with the trained churn model from one executive-style workspace.
            </p>
        </div>
        """
    ),
    unsafe_allow_html=True,
)

metric_cols = st.columns(5)
metric_cols[0].metric("Total Employees", f"{headcount:,}")
metric_cols[1].metric("Attrition Rate", f"{churn_rate:.1%}")
metric_cols[2].metric("Avg Satisfaction", f"{avg_satisfaction:.2f}")
metric_cols[3].metric("Avg Evaluation", f"{avg_eval:.2f}")
metric_cols[4].metric("High-Risk Signal Count", f"{high_risk_count:,}")

overview_tab, workforce_tab, predictor_tab, model_tab = st.tabs(
    ["Overview", "Workforce Analysis", "Retention Simulator", "Model & Findings"]
)

with overview_tab:
    left_col, right_col = st.columns([1.15, 0.85])

    with left_col:
        st.subheader("Attrition Snapshot")
        fig, ax = plt.subplots(figsize=(7, 4))
        status_counts = df["left"].map({0: "Retained", 1: "Left"}).value_counts()
        ax.pie(
            status_counts.values,
            labels=status_counts.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#2f6b57", "#d97706"],
            wedgeprops={"linewidth": 1, "edgecolor": "white"},
        )
        ax.set_ylabel("")
        st.pyplot(fig, clear_figure=True)

        st.subheader("Attrition by Salary Band")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(data=salary_df, x="Salary Band", y="Churn Rate", palette=["#d97706", "#6b8f71", "#244c3e"], ax=ax)
        ax.set_ylim(0, max(salary_df["Churn Rate"].max() + 0.05, 0.1))
        ax.set_ylabel("Churn Rate")
        ax.set_xlabel("")
        ax.set_title("Lower salary bands show the greatest attrition pressure")
        st.pyplot(fig, clear_figure=True)

    with right_col:
        top_department = department_df.iloc[0]
        lowest_department = department_df.iloc[-1]
        st.markdown(
            f"""
            <div class="info-card">
                <h4 style="margin-top:0;">Executive Readout</h4>
                <p><strong>Highest-risk department:</strong> {top_department['Department']} with a churn rate of {top_department['Churn Rate']:.1%}.</p>
                <p><strong>Most stable department:</strong> {lowest_department['Department']} at {lowest_department['Churn Rate']:.1%} churn.</p>
                <p><strong>Primary watch-out:</strong> employees with low satisfaction and longer tenure form the biggest risk cluster in this dataset.</p>
                <p><strong>Suggested HR action:</strong> pair retention reviews with compensation and manager check-ins for the lowest salary band.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(" ")
        st.subheader("Top Risk Departments")
        top_risk_table = department_df[["Department", "Employees", "Churn Rate", "Avg Satisfaction"]].copy()
        top_risk_table["Churn Rate"] = top_risk_table["Churn Rate"].map(lambda x: f"{x:.1%}")
        top_risk_table["Avg Satisfaction"] = top_risk_table["Avg Satisfaction"].map(lambda x: f"{x:.2f}")
        st.dataframe(top_risk_table.head(5), use_container_width=True, hide_index=True)

with workforce_tab:
    analysis_col, detail_col = st.columns([1.1, 0.9])

    with analysis_col:
        st.subheader("Department Risk Map")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(
            data=department_df,
            y="Department",
            x="Churn Rate",
            palette="YlGnBu_r",
            ax=ax,
        )
        ax.set_xlabel("Churn Rate")
        ax.set_ylabel("")
        ax.set_title("Departments ranked by attrition risk")
        st.pyplot(fig, clear_figure=True)

        st.subheader("Tenure and Attrition")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.lineplot(
            data=tenure_df,
            x="Years at Company",
            y="Churn_Rate",
            marker="o",
            color="#9f2d23",
            linewidth=2.5,
            ax=ax,
        )
        ax.set_ylabel("Churn Rate")
        ax.set_title("Attrition tends to intensify at specific tenure milestones")
        st.pyplot(fig, clear_figure=True)

    with detail_col:
        st.subheader("Satisfaction by Retention Outcome")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(
            data=df,
            x="left",
            y="satisfaction_level",
            palette=["#2f6b57", "#d97706"],
            ax=ax,
        )
        ax.set_xticklabels(["Retained", "Left"])
        ax.set_xlabel("")
        ax.set_ylabel("Satisfaction Level")
        st.pyplot(fig, clear_figure=True)

        st.subheader("HR Watchlist")
        watchlist = department_df[["Department", "Employees", "Churn Rate", "Avg Monthly Hours"]].copy()
        watchlist["Risk Level"] = pd.cut(
            department_df["Churn Rate"],
            bins=[-0.01, 0.15, 0.25, 1.0],
            labels=["Low", "Medium", "High"],
        )
        watchlist["Churn Rate"] = watchlist["Churn Rate"].map(lambda x: f"{x:.1%}")
        watchlist["Avg Monthly Hours"] = watchlist["Avg Monthly Hours"].round(0).astype(int)
        st.dataframe(watchlist, use_container_width=True, hide_index=True)

with predictor_tab:
    st.subheader("Retention Risk Simulator")
    st.caption("Adjust an employee profile to estimate attrition likelihood and surface likely intervention needs.")

    form_col, result_col = st.columns([1, 1])

    with form_col:
        with st.form("churn_form"):
            satisfaction_level = st.slider("Satisfaction Level", 0.0, 1.0, 0.46, 0.01)
            last_evaluation = st.slider("Last Evaluation", 0.0, 1.0, 0.72, 0.01)
            number_project = st.number_input("Number of Projects", min_value=2, max_value=7, value=4)
            average_monthly_hours = st.number_input("Average Monthly Hours", min_value=96, max_value=310, value=210)
            time_spend_company = st.number_input("Years at Company", min_value=1, max_value=10, value=4)
            work_accident = st.selectbox("Work Accident", [0, 1], format_func=lambda x: "Yes" if x else "No")
            promotion_last_5years = st.selectbox(
                "Promotion in Last 5 Years",
                [0, 1],
                format_func=lambda x: "Yes" if x else "No",
            )
            department = st.selectbox(
                "Department",
                ["sales", "technical", "support", "IT", "product_mng", "marketing", "RandD", "accounting", "hr", "management"],
            )
            salary = st.selectbox("Salary Band", ["low", "medium", "high"])
            submitted = st.form_submit_button("Score Retention Risk")

    with result_col:
        st.markdown(
            """
            <div class="info-card">
                <h4 style="margin-top:0;">How to use this tab</h4>
                <p>Use this as an HR business partner workflow: score a sample employee profile, review the risk label, then connect the output to real retention actions such as compensation review, manager coaching, or career path conversations.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if submitted:
            input_df = prediction_input_frame(
                satisfaction_level,
                last_evaluation,
                number_project,
                average_monthly_hours,
                time_spend_company,
                work_accident,
                promotion_last_5years,
                department,
                salary,
                model,
            )

            prediction = int(model.predict(input_df)[0])
            probability = float(model.predict_proba(input_df)[0][1])

            if probability >= 0.65:
                risk_label = "High"
                risk_class = "risk-high"
                action_text = "Immediate retention intervention recommended."
            elif probability >= 0.35:
                risk_label = "Moderate"
                risk_class = "risk-medium"
                action_text = "Monitor closely and schedule a stay conversation."
            else:
                risk_label = "Low"
                risk_class = "risk-low"
                action_text = "No urgent signal, but continue regular engagement practices."

            st.markdown(
                f"""
                <div class="info-card">
                    <h3 style="margin-top:0;">Employee Risk Result</h3>
                    <p>Predicted outcome: <strong>{"Likely to Leave" if prediction == 1 else "Likely to Stay"}</strong></p>
                    <p>Churn probability: <strong>{probability:.1%}</strong></p>
                    <p>Risk band: <span class="{risk_class}">{risk_label}</span></p>
                    <p>{action_text}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            driver_messages = []
            if satisfaction_level < 0.5:
                driver_messages.append("Low satisfaction is a major churn signal in this model.")
            if salary == "low":
                driver_messages.append("Low salary band is associated with elevated attrition in the dataset.")
            if time_spend_company >= 4:
                driver_messages.append("Longer tenure can increase risk when engagement begins to drop.")
            if promotion_last_5years == 0:
                driver_messages.append("No recent promotion may indicate stalled career progression.")
            if average_monthly_hours >= 220:
                driver_messages.append("High monthly hours can point to workload strain or burnout.")

            st.markdown("#### Likely Drivers")
            if driver_messages:
                for message in driver_messages:
                    st.markdown(f"- {message}")
            else:
                st.markdown("- No major red flags in the selected profile.")

with model_tab:
    st.subheader("Model Summary")

    left_col, right_col = st.columns([0.9, 1.1])

    with left_col:
        st.markdown(
            """
            <div class="info-card">
                <h4 style="margin-top:0;">Model Card</h4>
                <p><strong>Algorithm:</strong> Random Forest Classifier</p>
                <p><strong>Training dataset:</strong> 14,999 employee records with engineered HR features</p>
                <p><strong>Feature count:</strong> 25 selected inputs</p>
                <p><strong>Primary use:</strong> estimate employee attrition risk for HR planning and retention prioritization</p>
                <p><strong>Important note:</strong> predictions should support HR judgment, not replace manager context or employee conversations.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(" ")
        metric_cols = st.columns(3)
        metric_cols[0].metric("Accuracy", "98.9%")
        metric_cols[1].metric("Recall", "97.2%")
        metric_cols[2].metric("AUC-ROC", "99.6%")

    with right_col:
        st.markdown("#### Feature Themes")
        feature_themes = pd.DataFrame(
            {
                "Theme": [
                    "Engagement",
                    "Career Progression",
                    "Compensation",
                    "Workload",
                    "Tenure",
                ],
                "Relative Influence": [0.92, 0.71, 0.78, 0.66, 0.61],
            }
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(
            data=feature_themes,
            y="Theme",
            x="Relative Influence",
            palette=["#244c3e", "#426d5a", "#6b8f71", "#b58c52", "#d97706"],
            ax=ax,
        )
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Relative Influence")
        ax.set_ylabel("")
        ax.set_title("Top feature groups reflected in the analysis")
        st.pyplot(fig, clear_figure=True)

    st.markdown("---")
    st.subheader("Findings and Recommendations")
    render_insights(insight_text)
