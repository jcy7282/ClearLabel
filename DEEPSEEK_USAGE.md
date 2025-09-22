# DeepSeek Usage Documentation

## Prompts Used and Rationale
I used structured prompts to ensure **consistent, focused outputs** from the DeepSeek API.  
The core enrichment prompt included:
You are an expert cosmetic chemist and regulatory scientist.
	•	Input: product marketing claims + verified ingredient list (with known benefits from OBF).
	•	Task: evaluate alignment between claims and ingredient-backed benefits.
	•	Output: structured fields:
	•	Alignment score (0.0 to 1.0)
	•	Verdict (Perfect / Strong / Partial / Weak / No alignment)
	•	Rationale (short, evidence-based explanation).
This was chosen because:
- It **balances scientific rigor** with **human-readable explanations**.
- A numeric score enables sorting/ranking, while natural-language rationale adds context.

---

## Most Effective Enrichment Strategies
1. **Filtering by category (Skincare vs. Hair)**  
   Reduced runtime and ensured AI analysis was relevant to appearance-improving products.
2. **Ingredient-first normalization**  
   Sending INCI-standardized ingredient names improved AI consistency.
3. **Claims fallback**  
   If no official claims were found, fallback prompts asked DeepSeek to infer likely claims from highlights and category.

---

## Challenges & Solutions
| Challenge | Solution |
|-----------|----------|
| OBF missing or incomplete ingredient metadata | Implemented per-product lookup and `--claims-fallback`. |
| AI occasionally hallucinated | Restricted output schema (score, verdict, rationale). |
| Runtime constraints in demo | Added `--max-products` and `--ai-max` to cap processed items. |
| Truncated console output | Added `--pretty` + `--no-truncate` options to view full rationale. |

---

## Creative Applications Discovered
- Could extend to **fragrance allergen verification** (claims of “hypoallergenic” vs. actual IFRA-listed allergens).  
- Can help **regulatory compliance checks** by aligning with FDA/EMA ingredient safety categories.  
- Possible **retail integration**: generate consumer-friendly summaries (“This serum really brightens because it contains stabilized Vitamin C”).  

---

## Cost Estimate
(Just kidding — use all you want!)  
DeepSeek API was used efficiently with batching and selective filtering.