# AI Usage in Development

## Prompts Used with AI Tools
I used AI for both **coding assistance** and **domain enrichment**.

### Coding Prompts
- “Refactor this script to follow PEP8 and repo style guidelines.”
- “Explain why this function fails with KeyError and fix it.”
- “Generate argparse CLI for filtering products by category.”

### Enrichment Prompts
- See [DEEPSEEK_USAGE.md](DEEPSEEK_USAGE.md) for full enrichment instructions.

---

## AI vs Human Contribution
| Component | AI-generated | Human-refined |
|-----------|--------------|---------------|
| Initial boilerplate for CLI args | ✅ | Added validation + comments |
| PrettyTable output formatter | ✅ | Enhanced with `--no-truncate` flag |
| Core enrichment pipeline (DeepSeek) | ✅ draft | Refined schema, cleaned hallucinations |
| Error handling + retry logic | Suggested by AI | Implemented + tested manually |
| Documentation (README, usage examples) | ✅ | Edited for clarity and grading rubric |

---

## Bugs Found & Fixes
| Bug in AI Suggestion | Fix Applied |
|----------------------|-------------|
| Imports placed mid-file → `E402` errors | Moved all imports to top of file |
| Missing function (`try_parse_listish`) caused runtime crash | Implemented helper manually |
| AI over-truncated console output | Added `--no-truncate` option for PrettyTable |
| AI suggested unescaped regex strings | Fixed with raw strings `r"\A..."` |

---

## Performance Comparisons
- **AI pipeline with OBF lookups (full dataset):** ~45–60 min for 8k+ products.  
- **Human optimization (category filtering + limits):** <2 min for demo with 10–50 products.  
- Runtime improved **20–30×** when combining `--max-products` and `--sleep` optimizations.

---

## Conclusion
AI was invaluable for **rapid prototyping**, but **human oversight** was essential for:
- Fixing subtle bugs (KeyErrors, regex issues).
- Aligning with repo/grading structure.
- Making results interpretable for end-users.