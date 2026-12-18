from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "restaurant_data.csv"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
REPORT = OUT / "reports"
for folder in (FIG, REPORT):
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titleweight"] = "bold"

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(FIG / filename, dpi=160, bbox_inches="tight")
    plt.close()

def load_data():
    df = pd.read_csv(DATA_PATH)
    # Normalize column names only where needed; original source names are retained.
    return df

def level1_task1(df):
    lines = []
    lines.append("LEVEL 1 — TASK 1: DATA EXPLORATION AND PREPROCESSING")
    lines.append(f"Dataset dimensions: {df.shape[0]:,} rows × {df.shape[1]} columns")
    lines.append("\nColumn data types:\n" + df.dtypes.astype(str).to_string())
    missing = df.isna().sum().sort_values(ascending=False)
    lines.append("\nMissing values by column:\n" + missing.to_string())
    lines.append(f"\nDuplicate rows: {df.duplicated().sum():,}")

    cleaned = df.copy()
    # Convert known numeric columns safely.
    numeric_cols = [
        "Restaurant ID", "Country Code", "Longitude", "Latitude",
        "Average Cost for two", "Price range", "Aggregate rating", "Votes"
    ]
    for col in numeric_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Treat blank strings as missing; do not fabricate categorical values.
    object_cols = cleaned.select_dtypes(include="object").columns
    for col in object_cols:
        cleaned[col] = cleaned[col].replace(r"^\s*$", np.nan, regex=True)

    # Impute missing values conservatively: numeric median; categorical explicit label.
    # This preserves rows while making the treatment transparent.
    for col in cleaned.columns:
        if cleaned[col].isna().any():
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                median = cleaned[col].median()
                cleaned[col] = cleaned[col].fillna(median)
            else:
                cleaned[col] = cleaned[col].fillna("Unknown")

    # Remove exact duplicate records after reporting them.
    before = len(cleaned)
    cleaned = cleaned.drop_duplicates().copy()
    removed = before - len(cleaned)

    # Aggregate rating is a continuous target (0.0–5.0), not a classification label.
    rating_counts = cleaned["Aggregate rating"].value_counts(dropna=False).sort_index()
    lines.append(f"\nRows after conservative missing-value handling and duplicate removal: {len(cleaned):,}")
    lines.append(f"Duplicate rows removed: {removed:,}")
    lines.append("\nAggregate rating value counts:\n" + rating_counts.to_string())
    lines.append("\nInterpretation: Aggregate rating is numeric/continuous. Its distribution should be examined for concentration or skew; class-imbalance terminology is relevant only if ratings are deliberately grouped into classes.")
    (REPORT / "level1_task1_data_profile.txt").write_text("\n".join(lines), encoding="utf-8")
    cleaned.to_csv(OUT / "cleaned_restaurant_data.csv", index=False)

    plt.figure()
    plt.hist(cleaned["Aggregate rating"], bins=20, edgecolor="black", alpha=0.8)
    plt.title("Distribution of Aggregate Restaurant Ratings")
    plt.xlabel("Aggregate rating")
    plt.ylabel("Number of restaurants")
    save_plot("aggregate_rating_distribution.png")

    plt.figure()
    missing[missing > 0].sort_values().plot(kind="barh")
    plt.title("Missing Values by Column")
    plt.xlabel("Missing-value count")
    plt.ylabel("Column")
    save_plot("missing_values_by_column.png")
    return cleaned

def level1_task2(df):
    lines = ["LEVEL 1 — TASK 2: DESCRIPTIVE ANALYSIS"]
    numeric = df.select_dtypes(include=np.number)
    lines.append("Numerical descriptive statistics:\n" + numeric.describe().round(3).to_string())
    for col in ["Country Code", "City", "Cuisines"]:
        if col in df.columns:
            lines.append(f"\nTop values for {col}:\n{df[col].value_counts(dropna=False).head(15).to_string()}")
    cuisine_counts = (df["Cuisines"].dropna().str.split(",").explode().str.strip()
                      .replace("", np.nan).dropna().value_counts().head(15))
    city_counts = df["City"].value_counts().head(15)
    lines.append("\nTop cuisines (individual cuisine tokens):\n" + cuisine_counts.to_string())
    lines.append("\nTop cities by restaurant count:\n" + city_counts.to_string())
    (REPORT / "level1_task2_descriptive_analysis.txt").write_text("\n".join(lines), encoding="utf-8")

    plt.figure()
    city_counts.sort_values().plot(kind="barh")
    plt.title("Top 15 Cities by Number of Restaurants")
    plt.xlabel("Restaurant count")
    plt.ylabel("City")
    save_plot("top_cities_restaurant_count.png")

    plt.figure()
    cuisine_counts.sort_values().plot(kind="barh")
    plt.title("Top 15 Cuisines by Restaurant Count")
    plt.xlabel("Restaurant count")
    plt.ylabel("Cuisine")
    save_plot("top_cuisines_restaurant_count.png")

    stats = df.select_dtypes(include=np.number).describe().T
    stats.to_csv(OUT / "numerical_descriptive_statistics.csv")

def level1_task3(df):
    lines = ["LEVEL 1 — TASK 3: GEOSPATIAL ANALYSIS"]
    geo = df.dropna(subset=["Latitude", "Longitude"]).copy()
    # Exclude invalid coordinate ranges.
    geo = geo[geo["Latitude"].between(-90, 90) & geo["Longitude"].between(-180, 180)]
    lines.append(f"Rows with valid latitude/longitude: {len(geo):,}")
    lines.append("\nRestaurant counts by city:\n" + df["City"].value_counts().head(20).to_string())
    lines.append("\nRestaurant counts by country code:\n" + df["Country Code"].value_counts().head(20).to_string())
    city_rating = df.groupby("City", dropna=False).agg(
        restaurant_count=("Restaurant ID", "count"),
        average_rating=("Aggregate rating", "mean")
    ).sort_values("restaurant_count", ascending=False)
    lines.append("\nCity-level restaurant count and mean rating (top 20 cities):\n" + city_rating.head(20).round(3).to_string())
    corr = geo[["Latitude", "Longitude", "Aggregate rating"]].corr(numeric_only=True)
    lines.append("\nPearson correlations among latitude, longitude and rating:\n" + corr.round(4).to_string())
    lines.append("\nCaution: geographic correlation is descriptive and does not establish that location causes ratings.")
    (REPORT / "level1_task3_geospatial_analysis.txt").write_text("\n".join(lines), encoding="utf-8")
    city_rating.to_csv(OUT / "city_restaurant_rating_summary.csv")

    # Global scatter plot, sampled only for rendering speed if necessary.
    plot_df = geo.sample(min(len(geo), 5000), random_state=42)
    plt.figure(figsize=(12, 7))
    sc = plt.scatter(plot_df["Longitude"], plot_df["Latitude"],
                     c=plot_df["Aggregate rating"], cmap="viridis",
                     s=9, alpha=0.55)
    plt.colorbar(sc, label="Aggregate rating")
    plt.title("Geographical Distribution of Restaurants (sample up to 5,000)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    save_plot("restaurant_geographical_distribution.png")

    try:
        import folium
        center = [float(geo["Latitude"].median()), float(geo["Longitude"].median())]
        fmap = folium.Map(location=center, zoom_start=2, tiles="CartoDB positron")
        sample = geo.sample(min(len(geo), 1500), random_state=42)
        for _, row in sample.iterrows():
            popup = (f"{row.get('Restaurant Name', 'Restaurant')}<br>"
                     f"City: {row.get('City', 'Unknown')}<br>"
                     f"Rating: {row.get('Aggregate rating', 'N/A')}")
            folium.CircleMarker(
                location=[row["Latitude"], row["Longitude"]],
                radius=3, color="#2457A7", fill=True, fill_opacity=0.6,
                popup=popup
            ).add_to(fmap)
        fmap.save(str(OUT / "restaurant_locations_map.html"))
    except Exception as exc:
        (REPORT / "map_note.txt").write_text(
            f"Interactive Folium map could not be generated: {exc}\n"
            "The static geographical scatter plot is available in outputs/figures.",
            encoding="utf-8"
        )

def level2_task1(df):
    lines = ["LEVEL 2 — TASK 1: TABLE BOOKING AND ONLINE DELIVERY"]
    total = len(df)
    for col in ["Has Table booking", "Has Online delivery"]:
        counts = df[col].astype(str).str.strip().str.title().value_counts()
        yes = int((df[col].astype(str).str.strip().str.lower() == "yes").sum())
        lines.append(f"\n{col}:")
        lines.append(counts.to_string())
        lines.append(f"Yes: {yes:,} ({yes / total * 100:.2f}%)")
    booking_rating = df.groupby("Has Table booking")["Aggregate rating"].agg(["count", "mean", "median"]).round(3)
    lines.append("\nAverage rating with/without table booking:\n" + booking_rating.to_string())
    delivery_by_price = pd.crosstab(df["Price range"], df["Has Online delivery"], normalize="index") * 100
    lines.append("\nOnline delivery availability by price range (% within price range):\n" + delivery_by_price.round(2).to_string())
    (REPORT / "level2_task1_booking_delivery.txt").write_text("\n".join(lines), encoding="utf-8")
    booking_rating.to_csv(OUT / "table_booking_rating_comparison.csv")
    delivery_by_price.to_csv(OUT / "online_delivery_by_price_range_percent.csv")

    plt.figure()
    booking_rating["mean"].plot(kind="bar")
    plt.title("Average Rating: Restaurants With vs Without Table Booking")
    plt.xlabel("Has Table booking")
    plt.ylabel("Average aggregate rating")
    save_plot("average_rating_table_booking.png")

    delivery_by_price.plot(kind="bar", figsize=(10, 6))
    plt.title("Online Delivery Availability by Price Range")
    plt.xlabel("Price range")
    plt.ylabel("Percentage within price range")
    plt.xticks(rotation=0)
    save_plot("online_delivery_by_price_range.png")

def level2_task2(df):
    lines = ["LEVEL 2 — TASK 2: PRICE RANGE ANALYSIS"]
    counts = df["Price range"].value_counts().sort_index()
    avg_rating = df.groupby("Price range")["Aggregate rating"].agg(["count", "mean", "median"]).round(3)
    color_rating = df.groupby("Rating color")["Aggregate rating"].agg(["count", "mean"]).sort_values("mean", ascending=False).round(3)
    lines.append("Restaurant counts by price range:\n" + counts.to_string())
    lines.append("\nRating statistics by price range:\n" + avg_rating.to_string())
    lines.append("\nRating color summary:\n" + color_rating.to_string())
    if len(avg_rating):
        best_range = avg_rating["mean"].idxmax()
        lines.append(f"\nPrice range with highest average rating: {best_range} (mean rating {avg_rating.loc[best_range, 'mean']:.3f})")
    if len(color_rating):
        lines.append(f"Rating color associated with highest mean aggregate rating: {color_rating.index[0]} ({color_rating.iloc[0]['mean']:.3f})")
    (REPORT / "level2_task2_price_range_analysis.txt").write_text("\n".join(lines), encoding="utf-8")
    counts.to_csv(OUT / "price_range_counts.csv", header=["restaurant_count"])
    avg_rating.to_csv(OUT / "average_rating_by_price_range.csv")
    color_rating.to_csv(OUT / "average_rating_by_rating_color.csv")

    plt.figure()
    counts.plot(kind="bar")
    plt.title("Restaurants by Price Range")
    plt.xlabel("Price range")
    plt.ylabel("Restaurant count")
    plt.xticks(rotation=0)
    save_plot("restaurant_count_by_price_range.png")

    plt.figure()
    avg_rating["mean"].plot(kind="bar")
    plt.title("Average Aggregate Rating by Price Range")
    plt.xlabel("Price range")
    plt.ylabel("Average rating")
    plt.xticks(rotation=0)
    save_plot("average_rating_by_price_range.png")

    plt.figure()
    color_rating["mean"].sort_values().plot(kind="barh")
    plt.title("Average Aggregate Rating by Rating Color")
    plt.xlabel("Average rating")
    plt.ylabel("Rating color")
    save_plot("average_rating_by_rating_color.png")

def level2_task3(df):
    lines = ["LEVEL 2 — TASK 3: FEATURE ENGINEERING"]
    engineered = df.copy()
    engineered["Restaurant Name Length"] = engineered["Restaurant Name"].astype(str).str.len()
    engineered["Address Length"] = engineered["Address"].astype(str).str.len()
    engineered["Has Table Booking"] = (
        engineered["Has Table booking"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    )
    engineered["Has Online Delivery"] = (
        engineered["Has Online delivery"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    )
    engineered["Is Delivering Now"] = (
        engineered["Is delivering now"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    )
    engineered["Cuisine Count"] = engineered["Cuisines"].fillna("").apply(
        lambda x: len([v for v in str(x).split(",") if v.strip()])
    )
    engineered.to_csv(OUT / "feature_engineered_restaurant_data.csv", index=False)
    lines.append("Created features:")
    lines.extend([
        "- Restaurant Name Length: character count in restaurant name.",
        "- Address Length: character count in address.",
        "- Has Table Booking: Yes=1, No=0.",
        "- Has Online Delivery: Yes=1, No=0.",
        "- Is Delivering Now: Yes=1, No=0.",
        "- Cuisine Count: number of cuisine entries separated by commas."
    ])
    lines.append("\nFeature preview:\n" + engineered[[
        "Restaurant Name", "Restaurant Name Length", "Address Length",
        "Has Table Booking", "Has Online Delivery", "Is Delivering Now",
        "Cuisine Count"
    ]].head(10).to_string(index=False))
    (REPORT / "level2_task3_feature_engineering.txt").write_text("\n".join(lines), encoding="utf-8")
    engineered[[
        "Restaurant Name Length", "Address Length", "Has Table Booking",
        "Has Online Delivery", "Is Delivering Now", "Cuisine Count"
    ]].describe().round(3).to_csv(OUT / "engineered_feature_statistics.csv")

def main():
    df = load_data()
    cleaned = level1_task1(df)
    level1_task2(cleaned)
    level1_task3(cleaned)
    level2_task1(cleaned)
    level2_task2(cleaned)
    level2_task3(cleaned)
    print(f"Analysis complete. Original rows: {len(df):,}; cleaned rows: {len(cleaned):,}")
    print(f"Outputs saved under: {OUT}")

if __name__ == "__main__":
    main()
