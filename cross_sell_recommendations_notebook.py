# ---
# jupyter:
#   jupytext_format_version: '1.5'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Cross-Sell Recommendation Pipeline (Notebook Edition)
# 
# This Jupytext-formatted script mirrors `cross_sell_recommendations.py` while presenting each processing step inline (no helper functions) and providing explanations. Execute the cells sequentially to reproduce all recommendation algorithms plus descriptive outputs.

# %% [markdown]
# ## Imports and Configuration
# 
# We pull in core analytical libraries (pandas, numpy), embedding/similarity tooling (gensim, mlxtend), and path utilities. All heavy lifting happens with these standard packages.

# %%
import numpy as np
import pandas as pd
from pathlib import Path
from gensim.models import Word2Vec
from mlxtend.frequent_patterns import apriori as mlxtend_apriori
from mlxtend.frequent_patterns import association_rules

pd.options.display.float_format = "{:,.6f}".format

# %% [markdown]
# ## Load and Normalize the Orders Dataset
# 
# We locate `orders.tsv` (falling back to `order.tsv`), read it as a tab-separated file, then coerce column names into the expected schema (`OrderID`, `SKUName`, `GMV`, `CreatedAt`). The flexible renaming logic lets you ingest differently labeled exports without changing code.

# %%
candidates = [Path("orders.tsv"), Path("order.tsv")]
orders_path = next((path for path in candidates if path.exists()), None)
if orders_path is None:
    raise FileNotFoundError("orders.tsv (or order.tsv) not found in the project root.")

orders_df = pd.read_csv(orders_path, sep="\t")
column_aliases = {
    "OrderID": ["OrderID", "Order ID", "Profile ID", "ProfileID"],
    "SKUName": ["SKUName", "SKU Name", "Product Name", "Product", "SKU", "sku"],
    "GMV": ["GMV", "gmv", "GMV ", "Price"],
    "CreatedAt": ["CreatedAt", "Created At", "created_at", "Timestamp"],
}
for target, options in column_aliases.items():
    if target not in orders_df.columns:
        for option in options:
            if option in orders_df.columns:
                orders_df = orders_df.rename(columns={option: target})
                break

required_columns = ["OrderID", "SKUName", "GMV", "CreatedAt"]
missing_columns = [col for col in required_columns if col not in orders_df.columns]
if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

orders_df = orders_df.dropna(subset=required_columns).copy()
orders_df["CreatedAt"] = pd.to_datetime(orders_df["CreatedAt"], utc=True).dt.tz_convert(None)
orders_df["GMV"] = pd.to_numeric(orders_df["GMV"], errors="coerce").fillna(0)
orders_df.head()

# %% [markdown]
# ## Compute Recency and GMV Weights
# 
# We capture both time-since-order signals and within-order GMV share. The exponential decay uses a 30-day half-life, emphasizing recent purchases. GMV shares highlight high-value items within the same basket. Their product (`w`) becomes our master weight.

# %%
current_date = pd.Timestamp.utcnow().tz_convert(None)
days_since_order = (current_date - orders_df["CreatedAt"]).dt.total_seconds() / 86400.0
orders_df["time_weight"] = np.exp(-days_since_order.fillna(0) / 30.0)

max_gmv_per_order = orders_df.groupby("OrderID")["GMV"].transform("max").replace(0, np.nan)
orders_df["gmv_weight"] = (orders_df["GMV"] / max_gmv_per_order).fillna(0)
orders_df["w"] = orders_df["time_weight"] * orders_df["gmv_weight"]
orders_df[["OrderID", "SKUName", "GMV", "time_weight", "gmv_weight", "w"]].head()

# %% [markdown]
# ## Collapse to Unique Order–SKU Rows and Build Pair Statistics
# 
# Orders may contain duplicate SKUs; we sum their weights to avoid double counting. Then we create every ordered pair `(A,B)` within each order (excluding self-pairs) to obtain raw co-occurrence counts and weighted pair totals.

# %%
order_sku = (
    orders_df.groupby(["OrderID", "SKUName"], as_index=False)
    .agg({"w": "sum"})
    .rename(columns={"w": "w_sum"})
)

pair_rows = order_sku.merge(order_sku, on="OrderID", suffixes=("_a", "_b"))
pair_rows = pair_rows[pair_rows["SKUName_a"] != pair_rows["SKUName_b"]]
pair_stats = (
    pair_rows.groupby(["SKUName_a", "SKUName_b"], as_index=False)
    .agg(
        cooccurrence_count=("OrderID", "nunique"),
        weighted_pairs_w=("w_sum_a", "sum"),
    )
    .rename(columns={"SKUName_a": "sku_a", "SKUName_b": "sku_b"})
)
pair_stats.head()

# %% [markdown]
# ## Support Calculations (Weighted & Unweighted)
# 
# These aggregates feed confidence and lift calculations across multiple algorithms.

# %%
support_counts = order_sku.groupby("SKUName")["OrderID"].nunique()
support_weighted = orders_df.groupby("SKUName")["w"].sum()
total_orders = order_sku["OrderID"].nunique()
total_weight = orders_df["w"].sum()

metrics = pair_stats.merge(
    support_counts.rename("support_a"), left_on="sku_a", right_index=True, how="left"
)
metrics = metrics.merge(
    support_counts.rename("support_b"), left_on="sku_b", right_index=True, how="left"
)
metrics = metrics.merge(
    support_weighted.rename("support_weighted_a"), left_on="sku_a", right_index=True, how="left"
)
metrics = metrics.merge(
    support_weighted.rename("support_weighted_b"), left_on="sku_b", right_index=True, how="left"
)
metrics.fillna(
    {
        "support_a": 0,
        "support_b": 0,
        "support_weighted_a": 0.0,
        "support_weighted_b": 0.0,
    },
    inplace=True,
)
metrics.head()

# %% [markdown]
# ## Algorithms 1–3: Confidence & Lift Variants
# 
# - **Algorithm 1**: confidence using unweighted orders.  
# - **Algorithm 2**: lift = confidence / (support_B / total_orders).  
# - **Algorithm 3**: weighted version using `w` instead of raw counts.

# %%
metrics["confidence_1"] = np.divide(
    metrics["cooccurrence_count"],
    metrics["support_a"].replace(0, np.nan),
).fillna(0)

metrics["confidence_2"] = metrics["confidence_1"]
metrics["lift_2"] = np.divide(
    metrics["confidence_2"],
    metrics["support_b"].replace(0, np.nan) / total_orders if total_orders else np.nan,
).replace([np.inf, -np.inf], 0).fillna(0)

metrics["confidence_3"] = np.divide(
    metrics["weighted_pairs_w"],
    metrics["support_weighted_a"].replace(0, np.nan),
).fillna(0)

metrics["lift_3"] = np.divide(
    metrics["confidence_3"],
    metrics["support_weighted_b"].replace(0, np.nan) / total_weight if total_weight else np.nan,
).replace([np.inf, -np.inf], 0).fillna(0)

metrics[["sku_a", "sku_b", "confidence_1", "lift_2", "lift_3"]].head()

# %% [markdown]
# ## Algorithm 4: Binary Cosine Similarity
# 
# Using the unweighted supports and co-occurrence counts, cosine similarity simply becomes `count(A,B) / sqrt(support(A) * support(B))`.

# %%
cosine_denominator = np.sqrt(metrics["support_a"] * metrics["support_b"])
metrics["similarity_4"] = np.divide(
    metrics["cooccurrence_count"],
    cosine_denominator.replace(0, np.nan),
).fillna(0)
metrics[["sku_a", "sku_b", "similarity_4"]].head()

# %% [markdown]
# ## Algorithm 5: Item2Vec Embedding Similarity
# 
# Each order supplies a “sentence” of SKUs. We train a Skip-gram Word2Vec model (dimension 50) and compute cosine similarity between normalized embedding vectors for each pair. Missing embeddings default to zero similarity.

# %%
sequences = (
    orders_df.sort_values(["OrderID", "CreatedAt"])
    .groupby("OrderID")["SKUName"]
    .apply(list)
    .tolist()
)

w2v_model = None
if sequences:
    w2v_model = Word2Vec(
        sentences=sequences,
        vector_size=50,
        window=5,
        min_count=1,
        workers=1,
        sg=1,
        epochs=30,
        seed=42,
    )

embedding_unit_vectors = {}
if w2v_model is not None:
    for token in w2v_model.wv.index_to_key:
        vec = w2v_model.wv[token]
        norm = np.linalg.norm(vec)
        if norm > 0:
            embedding_unit_vectors[token] = vec / norm

metrics["similarity_5"] = 0.0
if embedding_unit_vectors:
    metrics["similarity_5"] = metrics.apply(
        lambda row: float(
            np.dot(
                embedding_unit_vectors.get(row["sku_a"], np.zeros(1)),
                embedding_unit_vectors.get(row["sku_b"], np.zeros(1)),
            )
        )
        if (row["sku_a"] in embedding_unit_vectors and row["sku_b"] in embedding_unit_vectors)
        else 0.0,
        axis=1,
    )

metrics[["sku_a", "sku_b", "similarity_5"]].head()

# %% [markdown]
# ## Algorithm 7: FP-Growth / Apriori Association Rules
# 
# We build a boolean order–SKU incidence matrix, mine frequent itemsets with FP-Growth (via `mlxtend.apriori`), and extract single-antecedent rules. The resulting support/confidence/lift columns are later merged into the master table.

# %%
transaction_matrix = (
    order_sku.assign(value=1)
    .pivot_table(index="OrderID", columns="SKUName", values="value", fill_value=0)
    .astype(bool)
)

apriori_support_threshold = max(1.0 / transaction_matrix.shape[0], 0.001) if not transaction_matrix.empty else 0.001
apriori_rules = pd.DataFrame(columns=["sku_a", "sku_b", "apriori_support", "apriori_confidence", "apriori_lift"])

if not transaction_matrix.empty:
    frequent_itemsets = mlxtend_apriori(
        transaction_matrix,
        min_support=apriori_support_threshold,
        use_colnames=True,
        max_len=2,
    )
    if not frequent_itemsets.empty:
        raw_rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.1)
        raw_rules = raw_rules[
            (raw_rules["antecedents"].apply(len) == 1) & (raw_rules["consequents"].apply(len) == 1)
        ]
        if not raw_rules.empty:
            apriori_rules = raw_rules.assign(
                sku_a=raw_rules["antecedents"].apply(lambda x: next(iter(x))),
                sku_b=raw_rules["consequents"].apply(lambda x: next(iter(x))),
                apriori_support=raw_rules["support"],
                apriori_confidence=raw_rules["confidence"],
                apriori_lift=raw_rules["lift"],
            )[["sku_a", "sku_b", "apriori_support", "apriori_confidence", "apriori_lift"]]

metrics = metrics.merge(apriori_rules, on=["sku_a", "sku_b"], how="left")
for col in ["apriori_support", "apriori_confidence", "apriori_lift"]:
    metrics[col] = metrics[col].fillna(0)
metrics[["sku_a", "sku_b", "apriori_lift"]].head()

# %% [markdown]
# ## Algorithm 6: Hybrid Ensemble Score
# 
# Per `sku_a`, we min–max normalize lift and similarity signals (Algorithms 2–5), then average them to form an ensemble score. This balances frequency-driven metrics with embedding-based similarities.

# %%
for source_col, norm_col in [
    ("lift_2", "norm_lift_2"),
    ("lift_3", "norm_lift_3"),
    ("similarity_4", "norm_similarity_4"),
    ("similarity_5", "norm_similarity_5"),
]:
    grouped = metrics.groupby("sku_a")[source_col]
    min_vals = grouped.transform("min")
    max_vals = grouped.transform("max")
    denom = max_vals - min_vals
    metrics[norm_col] = np.where(denom > 0, (metrics[source_col] - min_vals) / denom, 0.0)

metrics["final_score_6"] = (
    0.25 * metrics["norm_lift_2"]
    + 0.25 * metrics["norm_lift_3"]
    + 0.25 * metrics["norm_similarity_4"]
    + 0.25 * metrics["norm_similarity_5"]
)

metrics.drop(columns=["norm_lift_2", "norm_lift_3", "norm_similarity_4", "norm_similarity_5"], inplace=True)
metrics[["sku_a", "sku_b", "final_score_6"]].head()

# %% [markdown]
# ## Assemble Base and Per-Algorithm Tables
# 
# We curate the comprehensive pair table (`base_pairs_full`) plus per-algorithm views for downstream ranking/analysis. Each table focuses on the score relevant to a given algorithm.

# %%
base_columns = [
    "sku_a",
    "sku_b",
    "cooccurrence_count",
    "weighted_pairs_w",
    "support_a",
    "support_b",
    "support_weighted_a",
    "support_weighted_b",
    "confidence_1",
    "confidence_2",
    "lift_2",
    "confidence_3",
    "lift_3",
    "similarity_4",
    "similarity_5",
    "apriori_support",
    "apriori_confidence",
    "apriori_lift",
    "final_score_6",
]
base_pairs_full = metrics.reindex(columns=base_columns, fill_value=0)

rec_tables = {
    "algo1": base_pairs_full[["sku_a", "sku_b", "confidence_1"]].copy(),
    "algo2": base_pairs_full[["sku_a", "sku_b", "lift_2"]].copy(),
    "algo3": base_pairs_full[["sku_a", "sku_b", "lift_3"]].copy(),
    "algo4": base_pairs_full[["sku_a", "sku_b", "similarity_4"]].copy(),
    "algo5": base_pairs_full[["sku_a", "sku_b", "similarity_5"]].copy(),
    "algo6": base_pairs_full[["sku_a", "sku_b", "final_score_6"]].copy(),
    "algo7": base_pairs_full[["sku_a", "sku_b", "apriori_lift"]].copy(),
}

{name: df.head() for name, df in rec_tables.items()}

# %% [markdown]
# ## Top-10 Recommendation Tables
# 
# For each algorithm we retain the top 10 `sku_b` candidates per `sku_a`, sorted by the relevant score. These tables power quick lookup and human-readable comparisons.

# %%
algorithm_scores = {
    "algo1": "confidence_1",
    "algo2": "lift_2",
    "algo3": "lift_3",
    "algo4": "similarity_4",
    "algo5": "similarity_5",
    "algo6": "final_score_6",
    "algo7": "apriori_lift",
}

top10_tables = {}
for algo_name, score_col in algorithm_scores.items():
    table = (
        rec_tables[algo_name]
        .sort_values(["sku_a", score_col], ascending=[True, False])
        .groupby("sku_a")
        .head(10)
        .reset_index(drop=True)
        .rename(columns={score_col: "score"})
    )
    top10_tables[algo_name] = table

top10_tables["algo1"].head()

# %% [markdown]
# ## Compare Recommendations Across Algorithms
# 
# We inspect a few sample SKUs (first three unique names) and align the top-10 outputs from all seven algorithms. Filling missing scores with zeros emphasizes which algorithms surface particular pairings.

# %%
example_skus = orders_df["SKUName"].dropna().unique()[:3]
comparison_frames = {}

for sku in example_skus:
    comparison = pd.DataFrame(columns=["sku_b"])
    for idx, algo_name in enumerate(algorithm_scores.keys(), start=1):
        temp = top10_tables[algo_name]
        per_algo = (
            temp[temp["sku_a"] == sku][["sku_b", "score"]]
            .rename(columns={"score": f"score_algo{idx}"})
        )
        comparison = comparison.merge(per_algo, on="sku_b", how="outer")
    score_cols = [f"score_algo{i}" for i in range(1, 8)]
    comparison[score_cols] = comparison[score_cols].fillna(0)
    comparison["max_score"] = comparison[score_cols].max(axis=1)
    comparison = comparison.sort_values("max_score", ascending=False).drop(columns="max_score")
    comparison_frames[sku] = comparison.reset_index(drop=True)

for sku, frame in comparison_frames.items():
    print(f"Recommendations for SKU: {sku}")
    if frame.empty:
        print("No recommendations available.\n")
    else:
        print(frame.head(10).to_string(index=False))
        print()

# %% [markdown]
# ## Next Steps
# 
# - Persist any of the generated tables (`base_pairs_full`, `rec_algoX`, `top10_algoX`) to disk for downstream analysis.  
# - Tune hyperparameters (recency decay, Word2Vec settings, Apriori thresholds, ensemble weights) to fit your business use-case.  
# - Swap out example SKUs or integrate this logic into a dashboard/notebook to interactively explore recommendations.
