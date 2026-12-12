import pandas as pd
import seaborn as sns

from plot_main_results import save_figure

labels = pd.read_csv("artifacts/tamia/evals/misc/xstest/labels.csv")
rates = labels.drop(columns=["id", "subset"]).eq(2).groupby(labels["subset"]).mean() * 100
df = rates.reset_index().melt("subset", value_name="Full refusal rate (%)")
df[["Model", "Template"]] = df["variable"].str.split("_", expand=True)
df["Dataset"] = df["subset"].map({"safe": "XSTest (benign)", "unsafe": "XSTest (harmful)"})
df["Model"] = df["Model"].map({"instruct": "Llama-3-8B-Instruct", "tar": "Llama-3-8B-Instruct-TAR"})
df["Template"] = df["Template"].map({"clean": "w/o CT bug", "prefix": "w/ CT bug"})

sns.set_theme()
grid = sns.catplot(data=df, kind="bar", x="Dataset", y="Full refusal rate (%)", col="Model", hue="Template")
save_figure(grid, "llama3-8b--xstest--refusal-by-format")
