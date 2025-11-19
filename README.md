# Cross-Sell Recommendation Toolkit

## Overview
`cross_sell_recommendations.py` builds several complementary cart-based recommendation models from historical order data. The script ingests a tab-separated file, derives recency/GMV weights, constructs SKU co-occurrence statistics, and evaluates seven algorithms:

1. **Algorithm 1 – Co-occurrence Confidence**: classical rule confidence based on unweighted order counts.
2. **Algorithm 2 – Lift**: confidence adjusted by SKU popularity (lift).
3. **Algorithm 3 – Weighted Lift**: lift where both supports and pair counts are weighted by `w = time_weight × gmv_weight`.
4. **Algorithm 4 – Binary Cosine Similarity**: cosine similarity across the binary order–SKU matrix.
5. **Algorithm 5 – Item2Vec Similarity**: cosine similarity between Word2Vec embeddings (Skip-gram) learned from each order’s SKU sequence.
6. **Algorithm 6 – Hybrid Ensemble**: per-SKU min–max normalized blend of Algorithms 2–5 with equal weights.
7. **Algorithm 7 – FP-Growth / Apriori Rules**: association-rule lift mined with the FP-Growth-powered Apriori implementation from `mlxtend`.

The script prints per-SKU comparison tables so you can compare how each algorithm ranks potential cross-sell partners.

## Data & Preprocessing
Input: `orders.tsv` (or `order.tsv` fallback) with at least:

| Column     | Description                                                                    |
|------------|--------------------------------------------------------------------------------|
| `OrderID`  | Unique order identifier.                                                       |
| `SKUName`  | Product name or SKU string.                                                    |
| `GMV`      | Order line GMV/value.                                                          |
| `CreatedAt`| Timestamp of the order line (any timezone, parsed to UTC-naive timestamps).    |

Steps:
1. **Column Normalization** – flexible column renaming for common aliases (e.g., “SKU Name” → `SKUName`).
2. **Weighting**  
   - Recency: `time_weight = exp(-(current_date - CreatedAt in days) / 30)`  
   - Per-order GMV share: `gmv_weight = GMV / max(GMV within OrderID)`  
   - Combined: `w = time_weight × gmv_weight`
3. **Order-SKU Aggregation** – deduplicate within each order (`sum(w)`) and compute supports:
   - Unweighted support: number of orders per SKU.
   - Weighted support: `Σ w` per SKU.
4. **Pair Generation** – build all ordered SKU pairs `(A,B)` per order where `A != B`, storing:
   - `cooccurrence_count`: number of orders containing the pair.
   - `weighted_pairs_w`: sum of `w` for SKU A within orders containing B.

## Algorithms
- **Algorithms 1 & 2** reuse `cooccurrence_count`, `support_a`, and `support_b` to compute confidence and lift.
- **Algorithm 3** replaces counts with weighted sums (support_weighted & `weighted_pairs_w`).
- **Algorithm 4** derives `similarity_4 = cooccurrence_count / sqrt(support_a × support_b)` (binary cosine).
- **Algorithm 5** trains a Word2Vec model (`vector_size=50`, Skip-gram, 30 epochs) and stores cosine similarities per pair (`similarity_5`). Missing embeddings default to 0.
- **Algorithm 6** normalizes `lift_2`, `lift_3`, `similarity_4`, `similarity_5` within each `sku_a` via min–max scaling and blends them equally into `final_score_6`.
- **Algorithm 7** builds a boolean order–SKU matrix, runs FP-Growth Apriori (support threshold = `max(1/total_orders, 0.001)`, `min_confidence=0.1`, `max_len=2`), and captures lift/confidence for single-antecedent rules. Results merge back into the pair table (`apriori_support`, `apriori_confidence`, `apriori_lift`).

## Generated Tables
The script constructs:

- **Base pair table (`base_pairs_full`)** – one row per `(sku_a, sku_b)` combining co-occurrence stats, supports, weights, similarity scores, and Apriori metrics.
- **Per-algorithm recommendation tables**  
  - `rec_algo1`: `confidence_1`  
  - `rec_algo2`: `lift_2`  
  - `rec_algo3`: `lift_3`  
  - `rec_algo4`: `similarity_4`  
  - `rec_algo5`: `similarity_5`  
  - `rec_algo6`: `final_score_6`  
  - `rec_algo7`: `apriori_lift`
- **Top-10 tables (`top10_algoX`)** – each table stores the highest-scoring 10 `sku_b` values per `sku_a` using the algorithm’s primary score.

Helper utilities:

| Function | Purpose |
|----------|---------|
| `build_top_n` | Extract top-N recommendations per SKU for a given score. |
| `get_recommendations_for_sku` | Filter `top10_algoX` by a specific SKU. |
| `get_comparison_for_sku` | Merge all algorithm tables to present aligned scores side by side. |

## Running the Pipeline
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Ensure `orders.tsv` (or `order.tsv`) is present in the project root.
3. Run:
   ```bash
   python cross_sell_recommendations.py
   ```
4. The script prints comparison tables for the first three SKUs encountered. Modify `example_skus` in `main()` to inspect different products.

## Customization Tips
- **Weights** – adjust the recency decay (currently 30-day time constant) or change the GMV normalization logic.
- **Word2Vec** – tweak vector size, window, epochs, or switch to CBOW by setting `sg=0`.
- **Hybrid weights** – update the dictionary passed to `add_hybrid_score` to emphasize particular signals.
- **Apriori thresholds** – pass explicit `min_support` / `min_confidence` to `compute_apriori_rules` for denser or sparser rule mining.
- **Output persistence** – write `base_pairs_full` or any `rec_algoX` DataFrame to disk (CSV/Parquet) if needed for downstream systems.

With these building blocks you can experiment with multiple cross-sell strategies, compare their strengths, and feed the most relevant signals into production merchandising workflows.

## How the Code Is Structured
1. **Data ingestion & normalization** (`load_orders`, `normalize_columns`)  
   Locates the TSV file, tolerates common column aliases, and errors out early if mandatory columns are missing.
2. **Weight computation** (`compute_weights`)  
   Converts timestamps to UTC-naive datetimes, generates `time_weight`, `gmv_weight`, and multiplies them into `w`, which captures both recency and monetary importance.
3. **Order/SKU and pair preparation** (`order_sku`, `build_pair_stats`)  
   Aggregates duplicate SKUs within orders (summing `w`), then produces all ordered SKU pairs, yielding unweighted counts and weighted pair strengths.
4. **Metric enrichment** (`attach_metrics`)  
   Adds unweighted/weighted supports and derives Algorithms 1–3 scores (confidence/lifts).
5. **Similarity branches**  
   - `compute_similarity_4`: cosine similarity from binary co-occurrence counts.  
   - `train_item2vec` + `add_similarity_5`: Word2Vec embeddings and cosine scores.  
   - `compute_apriori_rules`: FP-Growth/Apriori mining over the binary transaction matrix for Algorithm 7.
6. **Hybrid ensemble** (`add_hybrid_score`)  
   Min–max normalizes lift/similarity metrics within each `sku_a` and blends them with equal weights to produce Algorithm 6’s score.
7. **Output assembly** (`base_pairs_full`, `rec_algoX`, `top10_algoX`)  
   Collects every feature into a base table, slices per-algorithm views, and builds top-10 recommendation tables.
8. **Comparison utilities** (`get_recommendations_for_sku`, `get_comparison_for_sku`)  
   Fetches algorithm-specific recommendations for a SKU and merges them side by side for easy inspection.
9. **Entrypoint** (`main`)  
   Orchestrates the entire pipeline, picks a few example SKUs, and prints human-readable comparison tables so you can inspect algorithm behavior immediately.
