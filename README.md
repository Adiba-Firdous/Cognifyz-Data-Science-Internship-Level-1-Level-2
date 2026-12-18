# Cognifyz Technologies — Data Science Internship
## Selected work: Level 1 + Level 2

This repository implements all six tasks from the supplied Cognifyz Data Science Internship task list using the supplied restaurant dataset.

### Project structure

```text
Cognifyz_Data_Science_Level1_Level2/
├── data/
│   └── restaurant_data.csv
├── notebooks/
│   └── Cognifyz_Level1_Level2.ipynb
├── outputs/
│   ├── figures/
│   └── reports/
├── src/
│   └── analysis.py
├── requirements.txt
├── run_analysis.py
└── README.md
```

### Tasks covered

**Level 1**
1. Data Exploration and Preprocessing — dataset dimensions, data types, missing values, duplicate rows, numeric conversion, handling missing values, and aggregate-rating distribution.
2. Descriptive Analysis — descriptive statistics, categorical distributions, top cuisines, and cities with the most restaurants.
3. Geospatial Analysis — restaurant coordinates, distribution across cities/countries, city-level ratings, coordinate/rating correlations, and an interactive HTML map when Folium is installed.

**Level 2**
1. Table Booking and Online Delivery — availability percentages, average ratings by table-booking status, and delivery availability by price range.
2. Price Range Analysis — most common price range, average rating by price range, and average rating by rating color.
3. Feature Engineering — restaurant-name length, address length, cuisine count, and binary booking/delivery features.

### Dataset

The project uses the CSV supplied with the internship brief. It contains restaurant-level records and fields such as `City`, `Cuisines`, `Latitude`, `Longitude`, `Has Table booking`, `Has Online delivery`, `Price range`, `Aggregate rating`, and `Votes`.

### Setup (Windows PowerShell)

1. Install Python 3.10 or newer.
2. Open this project folder in VS Code.
3. Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

5. Run the complete analysis:

```powershell
python run_analysis.py
```

6. Open `notebooks/Cognifyz_Level1_Level2.ipynb` in VS Code or Jupyter for the notebook-based walkthrough.

### Important methodology notes

- The source dataset is retained unchanged in `data/restaurant_data.csv`.
- A separate cleaned dataset is written to `outputs/cleaned_restaurant_data.csv`.
- Missing numeric values are filled with the column median; missing categorical values are labeled `Unknown`. This keeps records available while making the treatment explicit.
- Exact duplicate rows are removed from the cleaned analysis copy.
- `Aggregate rating` is a continuous numeric variable. Its distribution is plotted and tabulated; it is not automatically treated as a classification target.
- The geographical scatter plot is a visual overview. Correlation is descriptive and must not be interpreted as causation.
- The interactive map samples at most 1,500 points for browser performance. The static plot uses up to 5,000 points.

### Outputs

The script generates:
- Cleaned and feature-engineered CSV files
- Text reports for each task
- CSV summary tables
- PNG charts
- `restaurant_locations_map.html` (if Folium is installed)

### Academic integrity

Review the results, understand the code, and personalize the interpretation before submitting. The internship brief explicitly requires original work and warns against plagiarism or copying code. Cite the dataset/source as required by your institution and internship coordinator.
