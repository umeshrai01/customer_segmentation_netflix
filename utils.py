"""Feature engineering, cohort classification, and KMeans segmentation helpers."""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

REQUIRED_COLUMNS = (
    "User_ID",
    "Watch_Time_Hours",
    "Last_Login",
    "Subscription_Type",
)


def prepare_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Validate required fields and coerce numeric and datetime columns."""
    missing = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    df = raw_df.copy()
    df["Last_Login"] = pd.to_datetime(df["Last_Login"], errors="coerce")
    df["Watch_Time_Hours"] = pd.to_numeric(df["Watch_Time_Hours"], errors="coerce")
    df = df.dropna(subset=["Last_Login", "Watch_Time_Hours"]).copy()

    if len(df) < 2:
        raise ValueError("Dataset must contain at least 2 valid rows after cleaning.")

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute recency in days and quantile-based engagement tiers."""
    enriched = df.copy()
    enriched["Last_Login"] = pd.to_datetime(enriched["Last_Login"])
    reference_date = enriched["Last_Login"].max()
    enriched["days_since_last_login"] = (reference_date - enriched["Last_Login"]).dt.days

    low_th = enriched["Watch_Time_Hours"].quantile(0.33)
    high_th = enriched["Watch_Time_Hours"].quantile(0.66)

    def engagement(hours: float) -> str:
        if hours < low_th:
            return "Low"
        if hours < high_th:
            return "Medium"
        return "High"

    enriched["engagement_level"] = enriched["Watch_Time_Hours"].apply(engagement)
    return enriched


def customer_type(row: pd.Series) -> str:
    """Assign retention segment based on engagement tier and login recency."""
    if row["engagement_level"] == "High" and row["days_since_last_login"] < 60:
        return "Loyal"
    if row["engagement_level"] in ["Medium", "High"] and 60 < row["days_since_last_login"] <= 120:
        return "Dormant"
    return "Risky"


def run_kmeans(df: pd.DataFrame):
    """Fit a two-cluster KMeans model on standardized watch hours and recency."""
    clustered = df.copy()
    features = clustered[["Watch_Time_Hours", "days_since_last_login"]]
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=2, n_init="auto", random_state=42)
    clustered["ml_cluster"] = kmeans.fit_predict(scaled_features)
    return clustered, kmeans


def segment_users(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate, enrich, cluster, and extract discount-eligible users."""
    cleaned = prepare_dataset(raw_df)
    enriched = add_features(cleaned)
    enriched["segment"] = enriched.apply(customer_type, axis=1)
    segmented, _ = run_kmeans(enriched)

    discount_users = segmented[
        (segmented["segment"] == "Dormant")
        | ((segmented["segment"] == "Risky") & (segmented["engagement_level"] == "Medium"))
    ].copy()
    return segmented, discount_users
