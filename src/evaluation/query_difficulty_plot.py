import matplotlib.pyplot as plt


def plot_query_difficulty(csv_path="results/query_difficulty.csv",
                          save_path="results/plots/query_difficulty.png"):

    import pandas as pd
    import os

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    df = pd.read_csv(csv_path)

    counts = df["difficulty"].value_counts()

    plt.figure(figsize=(6,4))

    plt.bar(counts.index, counts.values)

    plt.title("Query Difficulty Distribution")
    plt.ylabel("Number of Queries")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved to {save_path}")