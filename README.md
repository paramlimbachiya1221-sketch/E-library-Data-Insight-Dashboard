# E-Library Data Insights Dashboard

A menu-based Python program that analyzes library borrowing data.

## Features
- CSV validation and cleaning (duplicates, missing and invalid values)
- Statistics using NumPy and Pandas
- Filtering by genre, date range and borrowing duration
- Bar chart, line graph, pie chart and heatmap

## Setup
    pip install pandas numpy matplotlib seaborn
    python library_dashboard.py

Keep `library_transactions.csv` in the same folder and press Enter when asked for the file path.

## Notes
- The dataset is AI-generated sample data and includes a few bad rows to test cleaning.
- A return is counted as late after 14 days.
- A frequent borrower has 5 or more transactions.
- The dataset has no time column, so the heatmap shows day of week vs month.
