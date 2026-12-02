# Sentiment & Feature Gap Analysis of AI Assistant App Reviews

M.Sc. thesis project (Big Data & Business Analytics, FOM Hochschule Essen):
*User Sentiment Analysis of Google Play Reviews to Identify Feature Gaps and
Improvement Areas in AI Assistant Applications*

An end-to-end, statistically validated NLP pipeline that turns unstructured
Google Play reviews into ranked, app-specific product-improvement evidence.

## Dataset
- 98,895 cleaned English reviews of ChatGPT, Gemini, Perplexity and DeepSeek
- 24-month collection window, up to 25,000 reviews per app (google-play-scraper)
- Preprocessing: deduplication, language filtering, removal of reviews under
  5 words, text normalisation (NLTK lemmatisation)

## Pipeline
1. **Sentiment**: RoBERTa (cardiffnlp/twitter-roberta-base-sentiment-latest),
   cross-checked with VADER and star ratings
2. **ABSA**: spaCy dependency parsing with a 51-term AI-assistant aspect vocabulary
3. **Topic modelling**: Gensim LDA on negative reviews; topic count chosen with a
   c_v coherence sweep (8 topics)
4. **Feature gap scoring**: TF-IDF + a lift-and-negativity score (square-root
   dampened) to rank app-specific gaps, plus regex-based feature-request mining
5. **Statistics**: Kruskal-Wallis, Dunn's test (Bonferroni), eta/epsilon-squared,
   logistic regression with covariate adjustment

## Key results
| Finding | Result |
|---|---|
| RoBERTa vs. star rating | r = 0.461 (VADER: r = 0.343), p < 0.001 |
| Negative reviews overall | 18.3% (ChatGPT 11.7% to DeepSeek 25.1%) |
| Top complaint aspects | server (840), error (466), response (461 mentions) |
| Cross-app difference | Kruskal-Wallis H = 1,015.2, p < 0.001; small effect (ε² ≈ 0.010) |
| DeepSeek negativity, adjusted for rating and length | OR = 1.60, p < 0.001 |
| Gemini negativity, adjusted | OR = 1.00, p = 0.993 (raw gap explained by ratings) |

Examples of top unmet requests: thread continuation and memory (Perplexity),
search quality (DeepSeek), video generation (Gemini), image generation (ChatGPT).

## Limitations
- Sentiment labels are model-generated and validated only against star ratings
  (moderate correlation); VADER is a coarse reference, not ground truth
- The cross-app effect size is statistically significant but small
- English-language Google Play reviews only; results reflect stated user
  experience, not engineering feasibility

## Tech stack
Python, pandas, scikit-learn, transformers, torch, spaCy, Gensim, NLTK,
vaderSentiment, statsmodels, scipy, matplotlib, seaborn

## Run it
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
jupyter notebook Thesis_Sentiment_Analysis.ipynb
```

## Author
Blessen Pallikunnath · [LinkedIn](https://linkedin.com/in/blessenpallikunnath)