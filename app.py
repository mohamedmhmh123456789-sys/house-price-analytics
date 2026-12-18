import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay, precision_recall_fscore_support
)

st.set_page_config(
    page_title="House Price Analytics",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Analytics")
st.caption("An interactive machine learning project: raw data → exploration → cleaning → visualization → modeling → evaluation")

REQUIRED_COLUMNS = [
    "Area_Sqft", "Age_Years", "Distance_To_City_Center_Km",
    "Furnishing_Status", "Location", "Property_Type", "Price"
]
ID_COLUMNS = ["House_ID", "Property_Code"]
NUMERIC_COLUMNS = ["Area_Sqft", "Age_Years", "Distance_To_City_Center_Km"]
FURNISHING_MAP = {
    "unfurnished": "Unfurnished",
    "un furnished": "Unfurnished",
    "semi furnished": "Semi-Furnished",
    "furnished": "Furnished",
}

def normalize_furnishing(value):
    if pd.isna(value):
        return np.nan
    value = str(value).lower().replace("#", " ").replace("_", " ").replace("-", " ")
    value = " ".join(value.split())
    return FURNISHING_MAP.get(value, value.title())

def make_clean_copy(raw):
    data = raw.copy()
    starting_rows = len(data)
    duplicates_removed = int(data.duplicated().sum())
    data = data.drop_duplicates()
    data = data.drop(columns=ID_COLUMNS, errors="ignore")

    for col in NUMERIC_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        if data[col].notna().any():
            data[col] = data[col].fillna(data[col].median())

    data["Price"] = pd.to_numeric(data["Price"], errors="coerce")
    data = data.dropna(subset=["Price"])
    data["Furnishing_Status"] = data["Furnishing_Status"].apply(normalize_furnishing)
    if data["Furnishing_Status"].notna().any():
        data["Furnishing_Status"] = data["Furnishing_Status"].fillna(
            data["Furnishing_Status"].mode().iloc[0]
        )

    # Apply the notebook's IQR clipping approach to numeric predictor columns.
    usable_iqr = [c for c in NUMERIC_COLUMNS if data[c].notna().any()]
    if usable_iqr:
        q1 = data[usable_iqr].quantile(0.25)
        q3 = data[usable_iqr].quantile(0.75)
        iqr = q3 - q1
        lower = (q1 - 1.5 * iqr).clip(lower=0)
        upper = q3 + 1.5 * iqr
        data[usable_iqr] = data[usable_iqr].clip(lower=lower, upper=upper, axis=1)

    data["Furnishing_Status"] = data["Furnishing_Status"].map({
        "Unfurnished": 0, "Semi-Furnished": 1, "Furnished": 2
    })
    data["Furnishing_Status"] = data["Furnishing_Status"].fillna(-1).astype(int)
    data = pd.get_dummies(data, columns=["Location", "Property_Type"], dtype=int)
    return data, {
        "starting_rows": starting_rows,
        "duplicates_removed": duplicates_removed,
        "ending_rows": len(data),
        "rows_removed": starting_rows - len(data)
    }

def show_missing_duplicates(data, label):
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{label} rows", f"{len(data):,}")
    c2.metric("Missing cells", f"{int(data.isna().sum().sum()):,}")
    c3.metric("Duplicate rows", f"{int(data.duplicated().sum()):,}")
    missing = data.isna().sum().rename("Missing values").to_frame()
    st.dataframe(missing, use_container_width=True)

def plot_before(data):
    left, right = st.columns(2)
    with left:
        st.markdown("**Area distribution and outliers (before cleaning)**")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(y=data["Area_Sqft"], ax=ax)
        ax.set_title("Area (before)")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Area vs. Price (before cleaning)**")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.scatterplot(data=data, x="Area_Sqft", y="Price", ax=ax, alpha=.65)
        ax.set_title("Area vs Price (before)")
        st.pyplot(fig)
        plt.close(fig)

def plot_after(data):
    left, right = st.columns(2)
    with left:
        st.markdown("**Area distribution (after cleaning)**")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(y=data["Area_Sqft"], ax=ax)
        ax.set_title("Area (after)")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Area vs. Price (after cleaning)**")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.scatterplot(data=data, x="Area_Sqft", y="Price", ax=ax, alpha=.65)
        ax.set_title("Area vs Price (after)")
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**Correlation heatmap**")
    numeric = data.select_dtypes(include=np.number)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(numeric.corr(), cmap="coolwarm", ax=ax)
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig)
    plt.close(fig)

def train_models(cleaned):
    if cleaned["Price"].nunique() < 3:
        raise ValueError("Price must contain enough distinct values to create three price categories.")
    model_data = cleaned.copy()
    model_data["Price_Category"] = pd.qcut(
        model_data["Price"], q=3, labels=False, duplicates="drop"
    )
    if model_data["Price_Category"].nunique() < 2:
        raise ValueError("The dataset does not contain enough distinct price groups for classification.")

    X = model_data.drop(columns=["Price", "Price_Category"], errors="ignore")
    X = X.select_dtypes(include=np.number).replace([np.inf, -np.inf], np.nan).fillna(0)
    y = model_data["Price_Category"].astype(int)

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    models = {
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = {
            "model": model,
            "predictions": pred,
            "accuracy": accuracy_score(y_test, pred),
            "report": classification_report(y_test, pred, output_dict=True, zero_division=0),
            "matrix": confusion_matrix(y_test, pred),
        }
    return X_train, X_test, y_train, y_test, results

with st.sidebar:
    st.header("Project navigation")
    st.markdown("1. Dataset upload\n2. Initial visualization\n3. Data cleaning\n4. Cleaned visualization\n5. Machine learning\n6. Evaluation")
    st.divider()
    uploaded_file = st.file_uploader("Upload the raw house-price CSV", type=["csv"])
    st.caption("Upload the original, uncleaned dataset to begin.")

if uploaded_file is None:
    st.info("Upload your original `house_price_prediction.csv` file in the sidebar to start.")
    st.markdown("### Expected dataset columns")
    st.code(", ".join(REQUIRED_COLUMNS + ID_COLUMNS))
    st.markdown("The application follows the workflow and preprocessing logic in your Jupyter Notebook.")
    st.stop()

try:
    raw_df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read this CSV file: {exc}")
    st.stop()

missing_columns = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
if missing_columns:
    st.error("This CSV does not match the columns used in your notebook.")
    st.write("Missing required columns:", missing_columns)
    st.write("Columns found:", list(raw_df.columns))
    st.stop()

if "raw_data" not in st.session_state or st.session_state.get("uploaded_name") != uploaded_file.name:
    st.session_state.raw_data = raw_df.copy()
    st.session_state.uploaded_name = uploaded_file.name
    st.session_state.cleaned_data = None
    st.session_state.cleaning_stats = None
    st.session_state.model_results = None

raw_df = st.session_state.raw_data

tabs = st.tabs([
    "① Raw Dataset",
    "② Initial Visualization",
    "③ Preprocessing",
    "④ Cleaned Visualization",
    "⑤ Machine Learning",
    "⑥ Evaluation"
])

with tabs[0]:
    st.header("1. Load the Uncleaned Dataset")
    st.write("The original uploaded data is preserved separately and is not modified.")
    a, b, c = st.columns(3)
    a.metric("Rows", f"{raw_df.shape[0]:,}")
    b.metric("Columns", f"{raw_df.shape[1]:,}")
    c.metric("File", uploaded_file.name)
    st.subheader("Dataset preview")
    st.dataframe(raw_df.head(20), use_container_width=True)
    st.subheader("Dataset information")
    info_df = pd.DataFrame({
        "Column": raw_df.columns,
        "Data type": [str(t) for t in raw_df.dtypes],
        "Non-null values": [int(raw_df[col].notna().sum()) for col in raw_df.columns],
        "Missing values": [int(raw_df[col].isna().sum()) for col in raw_df.columns],
    })
    st.dataframe(info_df, use_container_width=True)
    st.subheader("Descriptive statistics")
    st.dataframe(raw_df.describe(include="all").transpose(), use_container_width=True)

with tabs[1]:
    st.header("2. Initial Data Visualization")
    show_missing_duplicates(raw_df, "Raw dataset")
    plot_before(raw_df)

with tabs[2]:
    st.header("3. Data Preprocessing and Cleaning")
    st.markdown("""
    The application applies the same main cleaning steps as your notebook:
    - Remove duplicate rows.
    - Drop identifier columns (`House_ID`, `Property_Code`) when present.
    - Fill missing numerical values with the median.
    - Fill missing furnishing values with the mode.
    - Clip numerical outliers using the IQR method.
    - Standardize furnishing labels and encode them.
    - Apply one-hot encoding to `Location` and `Property_Type`.
    """)
    if st.button("Run data preprocessing", type="primary"):
        cleaned, stats = make_clean_copy(raw_df)
        st.session_state.cleaned_data = cleaned
        st.session_state.cleaning_stats = stats
        st.session_state.model_results = None
        st.success("Preprocessing completed successfully.")
    if st.session_state.cleaned_data is not None:
        stats = st.session_state.cleaning_stats
        x1, x2, x3 = st.columns(3)
        x1.metric("Original rows", stats["starting_rows"])
        x2.metric("Duplicates removed", stats["duplicates_removed"])
        x3.metric("Cleaned rows", stats["ending_rows"])
        st.subheader("Cleaned dataset preview")
        st.dataframe(st.session_state.cleaned_data.head(20), use_container_width=True)
        st.download_button(
            "Download cleaned dataset",
            data=st.session_state.cleaned_data.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_house_price_dataset.csv",
            mime="text/csv"
        )
    else:
        st.warning("Run preprocessing to unlock the cleaned-data analysis and ML stages.")

with tabs[3]:
    st.header("4. Visualization After Preprocessing")
    if st.session_state.cleaned_data is None:
        st.warning("Please run preprocessing in the previous tab first.")
    else:
        cleaned = st.session_state.cleaned_data
        show_missing_duplicates(cleaned, "Cleaned dataset")
        plot_after(cleaned)

with tabs[4]:
    st.header("5. Apply Machine Learning Models")
    if st.session_state.cleaned_data is None:
        st.warning("Please run preprocessing first.")
    else:
        st.markdown("""
        The target is derived from `Price` using three quantile-based categories:
        low, medium, and high price groups. The notebook's two classifiers are trained
        using an 80/20 train-test split and `random_state=42`.
        """)
        if st.button("Train Random Forest and Gradient Boosting", type="primary"):
            try:
                X_train, X_test, y_train, y_test, results = train_models(st.session_state.cleaned_data)
                st.session_state.model_results = {
                    "X_train": X_train, "X_test": X_test,
                    "y_train": y_train, "y_test": y_test,
                    "results": results
                }
                st.success("Both models were trained successfully.")
            except Exception as exc:
                st.error(f"Model training failed: {exc}")
        if st.session_state.model_results is not None:
            results = st.session_state.model_results["results"]
            metrics = pd.DataFrame([
                {"Model": name, "Accuracy": result["accuracy"]}
                for name, result in results.items()
            ])
            st.dataframe(metrics, use_container_width=True)
            st.bar_chart(metrics.set_index("Model"))

with tabs[5]:
    st.header("6. Evaluate and Discuss Model Results")
    if st.session_state.model_results is None:
        st.warning("Train the models in the previous tab first.")
    else:
        y_test = st.session_state.model_results["y_test"]
        results = st.session_state.model_results["results"]
        comparison = []
        for name, result in results.items():
            report = result["report"]
            weighted = report.get("weighted avg", {})
            comparison.append({
                "Model": name,
                "Accuracy": result["accuracy"],
                "Weighted precision": weighted.get("precision", 0),
                "Weighted recall": weighted.get("recall", 0),
                "Weighted F1-score": weighted.get("f1-score", 0),
            })
        comparison_df = pd.DataFrame(comparison)
        st.subheader("Model comparison")
        st.dataframe(comparison_df, use_container_width=True)
        st.bar_chart(comparison_df.set_index("Model")[["Accuracy", "Weighted F1-score"]])

        selected = st.selectbox("Select a model to inspect", list(results.keys()))
        result = results[selected]
        left, right = st.columns(2)
        with left:
            st.metric("Accuracy", f"{result['accuracy']:.2%}")
            st.subheader("Classification report")
            report_df = pd.DataFrame(result["report"]).transpose()
            st.dataframe(report_df.round(3), use_container_width=True)
        with right:
            st.subheader("Confusion matrix")
            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay(
                confusion_matrix=result["matrix"],
                display_labels=["Low", "Medium", "High"][:result["matrix"].shape[0]]
            ).plot(ax=ax, cmap="Blues", colorbar=False)
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Results discussion")
        best = comparison_df.sort_values("Accuracy", ascending=False).iloc[0]
        st.write(
            f"Based on this train-test split, **{best['Model']}** achieved the highest "
            f"accuracy ({best['Accuracy']:.2%}). Compare precision, recall, and F1-score "
            "as well as accuracy before deciding which model performs better. "
            "The confusion matrix helps identify which price categories are most often "
            "misclassified."
        )

st.divider()
st.caption("Academic project demo · House Price Analytics · Built with Streamlit and scikit-learn")
