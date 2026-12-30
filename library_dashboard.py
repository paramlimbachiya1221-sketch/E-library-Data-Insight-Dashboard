import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


class LibraryDashboard:
    """Load, clean, analyze and visualize library transaction data."""

    def __init__(self):
        self.df = None
        self.required_columns = [
            "Transaction ID", "Date", "User ID", "Book Title",
            "Genre", "Borrowing Duration (Days)"
        ]

    def load_data(self, file_path):
        """Load and validate the CSV file."""
        if not os.path.exists(file_path):
            print(f"[Error] File '{file_path}' not found.")
            return False
        if not file_path.lower().endswith(".csv"):
            print("[Error] Invalid file format. Please provide a .csv file.")
            return False
        try:
            raw_df = pd.read_csv(file_path)
        except Exception as e:
            print(f"[Error] Failed to read CSV file: {e}")
            return False

        # Check required columns
        missing_cols = []
        for col in self.required_columns:
            if col not in raw_df.columns:
                missing_cols.append(col)
        if missing_cols:
            print(f"[Error] Missing required columns: {missing_cols}")
            return False

        # Remove duplicates and missing values
        initial_rows = len(raw_df)
        raw_df = raw_df.drop_duplicates()
        raw_df = raw_df.dropna(subset=self.required_columns).copy()

        # Invalid dates / durations become NaN and are removed
        raw_df["Date"] = pd.to_datetime(raw_df["Date"], format="%Y-%m-%d", errors="coerce")
        raw_df["Borrowing Duration (Days)"] = pd.to_numeric(
            raw_df["Borrowing Duration (Days)"], errors="coerce")

        valid_indices = []
        for idx, row in raw_df.iterrows():
            duration = row["Borrowing Duration (Days)"]
            if pd.notna(row["Date"]) and pd.notna(duration) and duration > 0:
                valid_indices.append(idx)

        if not valid_indices:
            print("[Error] No valid records found in the file.")
            return False
        self.df = raw_df.loc[valid_indices].copy()

        # Computed columns
        self.df["Month"] = self.df["Date"].dt.to_period("M").astype(str)
        self.df["Day_of_Week"] = self.df["Date"].dt.day_name()
        self.df["Late_Return"] = self.df["Borrowing Duration (Days)"] > 14
        user_counts = self.df["User ID"].map(self.df["User ID"].value_counts())
        self.df["Frequent_Borrower"] = user_counts >= 5

        print(f"[Success] Loaded '{file_path}'. Valid records: {len(self.df)}/{initial_rows}.")
        return True

    def calculate_statistics(self):
        """Calculate key metrics using NumPy and Pandas."""
        if self.df is None or self.df.empty:
            print("[Warning] No data loaded.")
            return None

        durations = self.df["Borrowing Duration (Days)"].to_numpy()
        book_counts = self.df["Book Title"].value_counts()

        return {
            "total_transactions": len(self.df),
            "unique_users": self.df["User ID"].nunique(),
            "most_borrowed_book": f"{book_counts.idxmax()} ({book_counts.max()} times)",
            "top_genre": self.df["Genre"].value_counts().idxmax(),
            "busiest_day": self.df["Day_of_Week"].value_counts().idxmax(),
            "avg_duration": np.mean(durations),
            "std_duration": np.std(durations),
            "min_duration": np.min(durations),
            "max_duration": np.max(durations),
            "late_returns": int(self.df["Late_Return"].sum()),
        }

    def filter_transactions(self, condition):
        """
        Filter using a dictionary with optional keys:
        genre, start_date, end_date, min_duration
        """
        if self.df is None or self.df.empty:
            print("[Warning] No data loaded to filter.")
            return None

        result = self.df.copy()
        try:
            if condition.get("genre"):
                result = result[result["Genre"].str.lower() == condition["genre"].lower()]
            if condition.get("start_date"):
                result = result[result["Date"] >= pd.to_datetime(condition["start_date"])]
            if condition.get("end_date"):
                result = result[result["Date"] <= pd.to_datetime(condition["end_date"])]
            if condition.get("min_duration") is not None:
                result = result[result["Borrowing Duration (Days)"] >= condition["min_duration"]]
        except (ValueError, TypeError):
            print("[Error] Invalid date. Use YYYY-MM-DD format.")
            return None
        return result

    def generate_report(self):
        """Print a summary report."""
        stats = self.calculate_statistics()
        if not stats:
            return

        print("\n" + "=" * 55)
        print("       E-LIBRARY DATA INSIGHTS SUMMARY REPORT")
        print("=" * 55)
        print(f"Total Transactions     : {stats['total_transactions']}")
        print(f"Unique Users           : {stats['unique_users']}")
        print(f"Most Borrowed Book     : {stats['most_borrowed_book']}")
        print(f"Most Popular Genre     : {stats['top_genre']}")
        print(f"Busiest Day of Week    : {stats['busiest_day']}")
        print("-" * 55)
        print("Borrowing Duration Statistics (NumPy):")
        print(f"  - Average Duration   : {stats['avg_duration']:.2f} days")
        print(f"  - Std Deviation      : {stats['std_duration']:.2f} days")
        print(f"  - Min / Max Duration : {stats['min_duration']:.0f} / {stats['max_duration']:.0f} days")
        print(f"  - Late Returns (>14d): {stats['late_returns']}")
        print("-" * 55)
        print("Genre-wise Summary:")
        summary = self.df.groupby("Genre")["Borrowing Duration (Days)"].agg(["count", "mean"])
        print(summary.round(2).to_string())
        print("-" * 55)
        print("Total Borrowings per Book:")
        print(self.df["Book Title"].value_counts().to_string())
        print("-" * 55)
        print("Top 3 Frequent Borrowers:")
        for user, count in self.df["User ID"].value_counts().head(3).items():
            print(f"  - {user}: {count} books borrowed")
        print("=" * 55)

    def visualize_dashboard(self):
        """Show bar chart, line graph, pie chart and heatmap."""
        if self.df is None or self.df.empty:
            print("[Warning] No data loaded to visualize.")
            return

        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle("E-Library Data Insights Dashboard", fontsize=18, fontweight="bold")

        # 1. Bar chart
        top_books = self.df["Book Title"].value_counts().head(5)
        colors = sns.color_palette("viridis", len(top_books))
        axes[0, 0].barh(top_books.index, top_books.values, color=colors,
                        label="Times borrowed")
        axes[0, 0].invert_yaxis()
        axes[0, 0].set_title("Top 5 Most Borrowed Books", fontweight="bold")
        axes[0, 0].set_xlabel("Number of Times Borrowed")
        axes[0, 0].set_ylabel("Book Title")
        axes[0, 0].legend(loc="lower right")

        # 2. Line graph
        monthly = self.df.groupby("Month").size()
        axes[0, 1].plot(monthly.index, monthly.values, marker="o",
                        color="#e74c3c", label="Borrowings")
        axes[0, 1].set_title("Borrowing Trends Over Months", fontweight="bold")
        axes[0, 1].set_xlabel("Month")
        axes[0, 1].set_ylabel("Total Borrowings")
        axes[0, 1].tick_params(axis="x", rotation=30)
        axes[0, 1].legend()

        # 3. Pie chart
        genres = self.df["Genre"].value_counts()
        wedges = axes[1, 0].pie(genres.values, autopct="%1.1f%%", startangle=140,
                                colors=sns.color_palette("pastel"))[0]
        axes[1, 0].legend(wedges, genres.index, title="Genre",
                          loc="center left", bbox_to_anchor=(1, 0.5))
        axes[1, 0].set_title("Books Borrowed by Genre", fontweight="bold")

        # 4. Heatmap (dataset has no time column, so Day vs Month)
        days = ["Monday", "Tuesday", "Wednesday", "Thursday",
                "Friday", "Saturday", "Sunday"]
        pivot = self.df.pivot_table(
            index="Day_of_Week", columns="Month", values="Transaction ID",
            aggfunc="count", fill_value=0).reindex(days, fill_value=0).astype(int)
        sns.heatmap(pivot, annot=True, fmt="d", cmap="YlGnBu", ax=axes[1, 1],
                    cbar_kws={"label": "Borrowings"})
        axes[1, 1].set_title("Borrowing Activity (Day vs Month)", fontweight="bold")
        axes[1, 1].set_xlabel("Month")
        axes[1, 1].set_ylabel("Day of Week")

        plt.tight_layout()
        plt.show()


def main():
    dashboard = LibraryDashboard()

    print("=== Welcome to the E-Library Data Insights Dashboard ===")
    file_path = input("Enter CSV file path (press Enter for 'library_transactions.csv'): ").strip()
    if not file_path:
        file_path = "library_transactions.csv"
    if not dashboard.load_data(file_path):
        return

    while True:
        print("\nChoose an option:")
        print("1. Generate Summary Report & Statistics")
        print("2. Filter Transactions")
        print("3. Show Visualizations Dashboard")
        print("4. Exit")
        choice = input("Enter your choice (1-4): ").strip()

        if choice == "1":
            dashboard.generate_report()
        elif choice == "2":
            print("\n--- Filter Criteria (leave blank to skip) ---")
            genre = input("Genre (e.g., Fiction, Technology, Self-Help): ").strip()
            start_date = input("Start Date (YYYY-MM-DD): ").strip()
            end_date = input("End Date (YYYY-MM-DD): ").strip()
            min_input = input("Minimum Borrowing Duration (Days): ").strip()
            result = dashboard.filter_transactions({
                "genre": genre,
                "start_date": start_date,
                "end_date": end_date,
                "min_duration": int(min_input) if min_input.isdecimal() else None,
            })
            if result is not None and not result.empty:
                print(f"\nFound {len(result)} matching transactions:")
                print(result[dashboard.required_columns].to_string(index=False))
            else:
                print("\n[Info] No transactions matched your filter criteria.")
        elif choice == "3":
            print("\n[Info] Close the graph window to return to the menu.")
            dashboard.visualize_dashboard()
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("[Error] Please enter a number between 1 and 4.")


if __name__ == "__main__":
    main()
