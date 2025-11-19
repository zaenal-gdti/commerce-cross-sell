import numpy as np
import pandas as pd
from pathlib import Path
from gensim.models import Word2Vec
from mlxtend.frequent_patterns import apriori as mlxtend_apriori
from mlxtend.frequent_patterns import association_rules


def load_orders():
    candidates = [Path("orders.tsv"), Path("order.tsv")]
    for candidate in candidates:
        if candidate.exists():
            return pd.read_csv(candidate, sep="\t")
    raise FileNotFoundError("orders.tsv not found")


def normalize_columns(df):
    column_aliases = {
        "OrderID": ["OrderID", "Order ID", "Profile ID", "ProfileID"],
        "SKUName": [
            "SKUName",
            "SKU Name",
            "Product Name",
            "Product",
            "sku",
            "SKU",
        ],
        "GMV": ["GMV", "gmv", "GMV ", "Price"],
        "CreatedAt": ["CreatedAt", "Created At", "created_at", "Timestamp"],
    }
    for target, options in column_aliases.items():
        if target not in df.columns:
            for option in options:
                if option in df.columns:
                    df = df.rename(columns={option: target})
                    break
    required = ["OrderID", "SKUName", "GMV", "CreatedAt"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def compute_weights(df):
    df = df.dropna(subset=["OrderID", "SKUName", "GMV", "CreatedAt"]).copy()
    df["CreatedAt"] = pd.to_datetime(df["CreatedAt"], utc=True).dt.tz_convert(None)
    df["GMV"] = pd.to_numeric(df["GMV"], errors="coerce").fillna(0)
    current_date = pd.Timestamp.utcnow().tz_convert(None)
    day_diff = (current_date - df["CreatedAt"]).dt.total_seconds() / 86400.0
    day_diff = day_diff.fillna(0)
    df["time_weight"] = np.exp(-day_diff / 30.0)
    order_max = df.groupby("OrderID")["GMV"].transform("max").replace(0, np.nan)
    df["gmv_weight"] = (df["GMV"] / order_max).fillna(0)
    df["w"] = df["time_weight"] * df["gmv_weight"]
    return df


def build_pair_stats(order_sku):
    if order_sku.empty:
        return pd.DataFrame(columns=["sku_a", "sku_b", "cooccurrence_count", "weighted_pairs_w"])
    pair_df = order_sku.merge(order_sku, on="OrderID", suffixes=("_a", "_b"))
    pair_df = pair_df[pair_df["SKUName_a"] != pair_df["SKUName_b"]]
    if pair_df.empty:
        return pd.DataFrame(columns=["sku_a", "sku_b", "cooccurrence_count", "weighted_pairs_w"])
    pair_stats = (
        pair_df.groupby(["SKUName_a", "SKUName_b"], as_index=False)
        .agg(cooccurrence_count=("OrderID", "nunique"), weighted_pairs_w=("w_a", "sum"))
        .rename(columns={"SKUName_a": "sku_a", "SKUName_b": "sku_b"})
    )
    return pair_stats


def attach_metrics(base_pairs, support_counts, support_weighted, total_orders, total_weight):
    metrics = base_pairs.copy()
    if metrics.empty:
        for col in [
            "support_a",
            "support_b",
            "support_weighted_a",
            "support_weighted_b",
            "confidence_1",
            "confidence_2",
            "lift_2",
            "confidence_3",
            "lift_3",
        ]:
            metrics[col] = pd.Series(dtype=float)
        return metrics
    metrics = metrics.merge(
        support_counts.rename("support_a"), left_on="sku_a", right_index=True, how="left"
    )
    metrics = metrics.merge(
        support_counts.rename("support_b"), left_on="sku_b", right_index=True, how="left"
    )
    metrics = metrics.merge(
        support_weighted.rename("support_weighted_a"),
        left_on="sku_a",
        right_index=True,
        how="left",
    )
    metrics = metrics.merge(
        support_weighted.rename("support_weighted_b"),
        left_on="sku_b",
        right_index=True,
        how="left",
    )
    metrics[["support_a", "support_b", "support_weighted_a", "support_weighted_b"]] = metrics[
        ["support_a", "support_b", "support_weighted_a", "support_weighted_b"]
    ].fillna(0)
    metrics["confidence_1"] = metrics["cooccurrence_count"] / metrics["support_a"].replace(0, np.nan)
    metrics["confidence_1"] = metrics["confidence_1"].fillna(0)
    metrics["confidence_2"] = metrics["confidence_1"]
    if total_orders > 0:
        metrics["lift_2"] = metrics["confidence_2"] / (
            metrics["support_b"].replace(0, np.nan) / total_orders
        )
    else:
        metrics["lift_2"] = 0
    metrics["lift_2"] = metrics["lift_2"].replace([np.inf, -np.inf], 0).fillna(0)
    metrics["confidence_3"] = metrics["weighted_pairs_w"] / metrics["support_weighted_a"].replace(
        0, np.nan
    )
    metrics["confidence_3"] = metrics["confidence_3"].fillna(0)
    if total_weight > 0:
        metrics["lift_3"] = metrics["confidence_3"] / (
            metrics["support_weighted_b"].replace(0, np.nan) / total_weight
        )
    else:
        metrics["lift_3"] = 0
    metrics["lift_3"] = metrics["lift_3"].replace([np.inf, -np.inf], 0).fillna(0)
    return metrics


def compute_similarity_4(metrics):
    if "similarity_4" not in metrics.columns:
        metrics["similarity_4"] = pd.Series(dtype=float)
    if metrics.empty:
        return metrics
    denom = np.sqrt(metrics["support_a"] * metrics["support_b"])
    metrics["similarity_4"] = np.where(denom > 0, metrics["cooccurrence_count"] / denom, 0.0)
    metrics["similarity_4"] = metrics["similarity_4"].fillna(0)
    return metrics


def build_sequences_for_word2vec(df):
    if df.empty:
        return []
    ordered = df.sort_values(["OrderID", "CreatedAt"])
    sequences = ordered.groupby("OrderID")["SKUName"].apply(list).tolist()
    return sequences


def train_item2vec(sequences, vector_size=50):
    if not sequences:
        return None
    model = Word2Vec(
        sentences=sequences,
        vector_size=vector_size,
        window=5,
        min_count=1,
        workers=1,
        sg=1,
        epochs=30,
        seed=42,
    )
    return model


def add_similarity_5(metrics, model):
    if "similarity_5" not in metrics.columns:
        metrics["similarity_5"] = pd.Series(dtype=float)
    if metrics.empty:
        return metrics
    if model is None:
        metrics["similarity_5"] = 0.0
        return metrics
    embeddings = {}
    for token in model.wv.index_to_key:
        vec = model.wv[token]
        norm = np.linalg.norm(vec)
        if norm > 0:
            embeddings[token] = vec / norm
    if not embeddings:
        metrics["similarity_5"] = 0.0
        return metrics

    def compute(row):
        vec_a = embeddings.get(row["sku_a"])
        vec_b = embeddings.get(row["sku_b"])
        if vec_a is None or vec_b is None:
            return 0.0
        return float(np.dot(vec_a, vec_b))

    metrics["similarity_5"] = metrics.apply(compute, axis=1)
    return metrics


def build_transaction_matrix(order_sku):
    if order_sku.empty:
        return pd.DataFrame()
    transaction_matrix = (
        order_sku.assign(value=1)
        .pivot_table(index="OrderID", columns="SKUName", values="value", fill_value=0)
        .astype(bool)
    )
    return transaction_matrix


def compute_apriori_rules(order_sku, min_support=None, min_confidence=0.1):
    matrix = build_transaction_matrix(order_sku)
    columns = ["sku_a", "sku_b", "apriori_support", "apriori_confidence", "apriori_lift"]
    if matrix.empty:
        return pd.DataFrame(columns=columns)
    total_orders = matrix.shape[0]
    support_threshold = min_support
    if support_threshold is None:
        support_threshold = max(1.0 / total_orders, 0.001)
    frequent_itemsets = mlxtend_apriori(
        matrix, min_support=support_threshold, use_colnames=True, max_len=2
    )
    if frequent_itemsets.empty:
        return pd.DataFrame(columns=columns)
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    if rules.empty:
        return pd.DataFrame(columns=columns)
    rules = rules[(rules["antecedents"].apply(len) == 1) & (rules["consequents"].apply(len) == 1)]
    if rules.empty:
        return pd.DataFrame(columns=columns)
    rules = rules.assign(
        sku_a=rules["antecedents"].apply(lambda x: next(iter(x))),
        sku_b=rules["consequents"].apply(lambda x: next(iter(x))),
        apriori_support=rules["support"],
        apriori_confidence=rules["confidence"],
        apriori_lift=rules["lift"],
    )
    return rules[columns].reset_index(drop=True)


def normalize_metric(metrics, column, new_column):
    if new_column not in metrics.columns:
        metrics[new_column] = pd.Series(dtype=float)
    if metrics.empty:
        return metrics
    group = metrics.groupby("sku_a")[column]
    min_vals = group.transform("min")
    max_vals = group.transform("max")
    denom = max_vals - min_vals
    metrics[new_column] = np.where(denom > 0, (metrics[column] - min_vals) / denom, 0.0)
    metrics[new_column] = metrics[new_column].fillna(0)
    return metrics


def add_hybrid_score(metrics, weights):
    if "final_score_6" not in metrics.columns:
        metrics["final_score_6"] = pd.Series(dtype=float)
    metrics = normalize_metric(metrics, "lift_2", "norm_lift_2")
    metrics = normalize_metric(metrics, "lift_3", "norm_lift_3")
    metrics = normalize_metric(metrics, "similarity_4", "norm_similarity_4")
    metrics = normalize_metric(metrics, "similarity_5", "norm_similarity_5")
    if metrics.empty:
        return metrics
    metrics["final_score_6"] = (
        weights.get("lift_2", 0) * metrics["norm_lift_2"]
        + weights.get("lift_3", 0) * metrics["norm_lift_3"]
        + weights.get("similarity_4", 0) * metrics["norm_similarity_4"]
        + weights.get("similarity_5", 0) * metrics["norm_similarity_5"]
    )
    metrics["final_score_6"] = metrics["final_score_6"].fillna(0)
    metrics = metrics.drop(
        columns=["norm_lift_2", "norm_lift_3", "norm_similarity_4", "norm_similarity_5"],
        errors="ignore",
    )
    return metrics


def build_top_n(rec_df, score_col):
    if rec_df.empty:
        return pd.DataFrame(columns=["sku_a", "sku_b", "score"])
    temp = rec_df.copy()
    temp[score_col] = temp[score_col].fillna(0)
    temp = temp.sort_values(["sku_a", score_col], ascending=[True, False])
    top_n = (
        temp.groupby("sku_a")
        .head(10)
        .reset_index(drop=True)[["sku_a", "sku_b", score_col]]
        .rename(columns={score_col: "score"})
    )
    return top_n


def get_recommendations_for_sku(sku, top_table):
    if top_table.empty:
        return pd.DataFrame(columns=["sku_b", "score"])
    recs = top_table[top_table["sku_a"] == sku][["sku_b", "score"]].reset_index(drop=True)
    return recs


def get_comparison_for_sku(
    sku,
    top10_algo1,
    top10_algo2,
    top10_algo3,
    top10_algo4,
    top10_algo5,
    top10_algo6,
    top10_algo7,
):
    comparison = pd.DataFrame(columns=["sku_b"])
    top_tables = [
        top10_algo1,
        top10_algo2,
        top10_algo3,
        top10_algo4,
        top10_algo5,
        top10_algo6,
        top10_algo7,
    ]
    for idx, top in enumerate(top_tables, start=1):
        frame = get_recommendations_for_sku(sku, top).rename(columns={"score": f"score_algo{idx}"})
        comparison = comparison.merge(frame, on="sku_b", how="outer")
    if comparison.empty:
        return comparison
    score_cols = [f"score_algo{i}" for i in range(1, 8)]
    comparison[score_cols] = comparison[score_cols].fillna(0)
    comparison["max_score"] = comparison[score_cols].max(axis=1)
    comparison = comparison.sort_values("max_score", ascending=False).drop(columns="max_score")
    return comparison.reset_index(drop=True)


def main():
    df = normalize_columns(load_orders())
    df = compute_weights(df)
    if df.empty:
        return
    total_weight = df["w"].sum()
    order_sku = df.groupby(["OrderID", "SKUName"], as_index=False).agg({"w": "sum"})
    support_counts = order_sku.groupby("SKUName")["OrderID"].nunique()
    support_weighted = df.groupby("SKUName")["w"].sum()
    total_orders = order_sku["OrderID"].nunique()
    base_pairs = build_pair_stats(order_sku)
    metrics = attach_metrics(base_pairs, support_counts, support_weighted, total_orders, total_weight)
    metrics = compute_similarity_4(metrics)
    sequences = build_sequences_for_word2vec(df)
    model = train_item2vec(sequences)
    metrics = add_similarity_5(metrics, model)
    apriori_rules = compute_apriori_rules(order_sku)
    if "apriori_support" not in metrics.columns:
        metrics["apriori_support"] = pd.Series(dtype=float)
        metrics["apriori_confidence"] = pd.Series(dtype=float)
        metrics["apriori_lift"] = pd.Series(dtype=float)
    if not apriori_rules.empty and not metrics.empty:
        metrics = metrics.merge(apriori_rules, on=["sku_a", "sku_b"], how="left", suffixes=("", "_apriori"))
        for col in ["apriori_support", "apriori_confidence", "apriori_lift"]:
            metrics[col] = metrics[[col, f"{col}_apriori"]].max(axis=1, skipna=True)
            metrics = metrics.drop(columns=[f"{col}_apriori"])
    elif metrics.empty and not apriori_rules.empty:
        metrics = apriori_rules.copy()
    metrics[["apriori_support", "apriori_confidence", "apriori_lift"]] = metrics[
        ["apriori_support", "apriori_confidence", "apriori_lift"]
    ].fillna(0)
    metrics = add_hybrid_score(
        metrics,
        {"lift_2": 0.25, "lift_3": 0.25, "similarity_4": 0.25, "similarity_5": 0.25},
    )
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
    rec_algo1 = base_pairs_full[["sku_a", "sku_b", "confidence_1"]].copy()
    rec_algo2 = base_pairs_full[["sku_a", "sku_b", "lift_2"]].copy()
    rec_algo3 = base_pairs_full[["sku_a", "sku_b", "lift_3"]].copy()
    rec_algo4 = base_pairs_full[["sku_a", "sku_b", "similarity_4"]].copy()
    rec_algo5 = base_pairs_full[["sku_a", "sku_b", "similarity_5"]].copy()
    rec_algo6 = base_pairs_full[["sku_a", "sku_b", "final_score_6"]].copy()
    rec_algo7 = base_pairs_full[["sku_a", "sku_b", "apriori_lift"]].copy()
    top10_algo1 = build_top_n(rec_algo1, "confidence_1")
    top10_algo2 = build_top_n(rec_algo2, "lift_2")
    top10_algo3 = build_top_n(rec_algo3, "lift_3")
    top10_algo4 = build_top_n(rec_algo4, "similarity_4")
    top10_algo5 = build_top_n(rec_algo5, "similarity_5")
    top10_algo6 = build_top_n(rec_algo6, "final_score_6")
    top10_algo7 = build_top_n(rec_algo7, "apriori_lift")
    example_skus = df["SKUName"].dropna().unique()[:3]
    for sku in example_skus:
        print(f"Recommendations for SKU: {sku}")
        comparison = get_comparison_for_sku(
            sku,
            top10_algo1,
            top10_algo2,
            top10_algo3,
            top10_algo4,
            top10_algo5,
            top10_algo6,
            top10_algo7,
        )
        if comparison.empty:
            print("No recommendations available.\n")
            continue
        print(comparison.head(10).to_string(index=False))
        print()


if __name__ == "__main__":
    main()
