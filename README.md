# Streaming Customer Segmentation Dashboard

Interactive Streamlit dashboard that segments streaming users into Loyal, Dormant, and Risky cohorts, validates behavior with KMeans clustering, and exports retention discount target lists.

## Segmentation Logic

Feature engineering and clustering live in `utils.py`:

1. `prepare_dataset`: Validates required fields (`User_ID`, `Watch_Time_Hours`, `Last_Login`, `Subscription_Type`) and coerces date and numeric columns before analysis.
2. `add_features`: Computes `days_since_last_login` from the maximum `Last_Login` date and assigns Low, Medium, or High `engagement_level` using the 33rd and 66th percentiles of `Watch_Time_Hours`.
3. `customer_type`: Assigns `Loyal` (High engagement, active within 60 days), `Dormant` (Medium or High engagement, inactive 61 to 120 days), and `Risky` (all remaining users).
4. `run_kmeans`: Scales `Watch_Time_Hours` and `days_since_last_login` with `StandardScaler` and fits a 2 cluster KMeans model (`ml_cluster`).
5. Retention targets (`app.py`): Selects Dormant users and Risky users with Medium engagement and provides a downloadable CSV (`discounted_users.csv`).

## Dashboard Tabs

1. Overview: User counts, segment distribution pie chart, and average watch time by segment.
2. Discount Targets: Filtered target table with CSV download.
3. User Behavior: Recency versus watch time scatter plot by segment.
4. ML Clusters: Cluster summary statistics and KMeans scatter visualization.

## Dataset Format

The dashboard loads the included 25,000 row sample dataset (`netflix_users.csv`) automatically on startup, and also lets you upload a custom CSV containing `User_ID`, `Watch_Time_Hours`, `Last_Login`, and `Subscription_Type`.

## Running Locally

```bash
git clone https://github.com/umeshrai01/customer_segmentation_netflix.git
cd customer_segmentation_netflix
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
