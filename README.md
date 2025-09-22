# ClearLabel: Ingredient Claim Verification with AI

## Project Overview
ClearLabel is a data pipeline that combines **real-world skincare product data**, **open ingredient databases**, and **AI-powered analysis** to evaluate whether product marketing claims align with verified ingredient benefits.  

The pipeline demonstrates how APIs, data lookups, cleaning, and LLM-based enrichment can be combined into one workflow that produces meaningful, market-relevant insights.

---

## Data Sources

### 1. Kaggle — Sephora Product Dataset
- File: `data/raw/product_info.csv`
- Contains ~8,500 products with details such as:
  - Product ID, name, brand
  - Ingredient lists
  - Price, rating, reviews
  - Marketing highlights and category hierarchy (e.g., *Skincare → Treatments → Serum*)

### 2. Open Beauty Facts (OBF) API
- Public API for ingredient metadata.
- Used to look up normalized **INCI ingredient names** and fetch associated categories and classes.
- Acts as a “ground truth” for ingredient functions.

### 3. DeepSeek API
- Large language model used for enrichment.
- Enhances the dataset by:
  - Comparing **product claims** (from Kaggle data) with **verified ingredient benefits** (from OBF).
  - Producing an **alignment score** and **verdict** (e.g., *Strong alignment*, *Partial alignment*).
  - Generating natural-language rationales for transparency.

---

## DeepSeek Enhancements

DeepSeek is the final stage of the pipeline. Its role is to answer:

**“Do the marketing claims of this product align with what its ingredients can actually deliver?”**

Enhancements include:
- **Claim normalization**: parsing product highlights into standardized benefits (e.g., “anti-aging” → *skin-conditioning*).
- **Ingredient benefit summarization**: condensing ingredient lists into a set of verified functions (e.g., antioxidant, hydrating).
- **Claim vs. benefit comparison**: DeepSeek evaluates overlap between brand claims and verified benefits.

### Alignment Score
- Formula:  
  `alignment_score = (# of claimed benefits found in verified benefits) ÷ (total # of claims)`
- Example:  
  - Claims: `["antioxidant", "brightening"]`  
  - Verified benefits: `["antioxidant", "brightening", "hydrating"]`  
  - Alignment Score: `2 ÷ 2 = 1.0` (perfect alignment)

The output includes:
- **Alignment score** (0.0–1.0)  
- **AI verdict** (*No alignment, Partial alignment, Strong alignment, Perfect alignment*)  
- **AI rationale**: short explanation of why the score was assigned  

---

## Installation

Clone this repository:
```bash
git clone https://github.com/<your-username>/clearlabel.git
cd clearlabel

## Usage Instructions

### Step 1: Run Ingredient Lookup (OBF)
Filter products from the Kaggle dataset and look up their ingredients in Open Beauty Facts.

```bash
python main.py \
  --primary Skincare --secondary Treatments --tertiary Serum \
  --max-products 10 \
  --per-product-complete \
  --sleep 0.1 --limit 60
Outputs:
	•	data/enriched/unique_ingredients.csv — normalized list of unique ingredients.
	•	data/enriched/obf_ingredients.csv — enriched ingredient metadata from OBF.

### Step 2: Run AI Enrichment (DeepSeek)
Evaluate claims vs. ingredient benefits using the DeepSeek API.
```bash
python deepseek_enrichment.py \
  --primary Skincare --secondary Treatments --tertiary Serum \
  --max-products 10 \
  --ai-max 10 \
  --claims-fallback \
  --pretty --sample-rows 5
Outputs:
	•	data/enriched/products_enriched.csv — cleaned dataset with claims + benefits.
	•	data/enriched/products_enriched_with_ai.csv — enriched dataset with AI verdicts, alignment scores, and rationales.

### Step 3: Preview Results in a Table

Use the helper script to display enriched results directly in the terminal.
```bash
python examples/print_results.py --rows 5 --no-truncate

Sample Output:
 product_name                          | brand_name | claims_normalized | benefits_summary             | alignment_score | ai_verdict         | ai_rationale
--------------------------------------+------------+-------------------+------------------------------+-----------------+--------------------+----------------------------------------------
 GENIUS Ultimate Anti-Aging Vitamin C+ | Algenist   | antioxidant       | antioxidant, brightening,…   | 0.8             | Partial alignment  | Vitamin C is a known antioxidant but lacks...
 Blue Algae Vitamin C Skinclarity      | Algenist   | antioxidant,…     | antioxidant, brightening,…   | 1.0             | Perfect alignment  | All claimed benefits are verified by ingre…# ClearLabel
