# Robustness Testing Notes

## Goal
To evaluate how sentiment models behave under realistic social-media noise, I tested each model on the original TweetEval test set and on perturbed versions of the same tweets.

## Perturbations used
- **Emoji injection:** appended a small number of emojis to each tweet.
- **Hashtag injection:** appended common hashtags.
- **Typos:** introduced character repetition in some words to simulate informal spelling.
- **Negation injection:** inserted “not” before common sentiment words using a simple rule.

## Models evaluated
- VADER (rule-based)
- TF-IDF + Logistic Regression
- DistilBERT (lite fine-tuning)
- BERTweet (lite fine-tuning)

## Results summary (Macro-F1)
(From `results/tables/robustness_results.csv`)

### Original test Macro-F1
- **VADER:** 0.5403  
- **TF-IDF+LR:** 0.5717  
- **DistilBERT-lite:** 0.6306  
- **BERTweet-lite:** 0.2172  

### Robustness trends (performance drop vs original)
- **Emoji perturbation:**
  - VADER drops notably (0.5403 → 0.3918).
  - TF-IDF+LR is unchanged (0.5717 → 0.5717), showing strong stability for this perturbation.
  - DistilBERT-lite drops slightly (0.6306 → 0.6244).
  - BERTweet-lite remains unchanged (0.2172 → 0.2172).

- **Hashtag perturbation (largest impact overall):**
  - VADER drops (0.5403 → 0.3620).
  - TF-IDF+LR drops heavily (0.5717 → 0.4106).
  - DistilBERT-lite drops heavily (0.6306 → 0.3449).
  - BERTweet-lite remains unchanged (0.2172 → 0.2172).
  This indicates hashtags strongly affect token/feature handling for most models, especially TF-IDF+LR and DistilBERT-lite.

- **Typo perturbation:**
  - VADER is almost unchanged (0.5403 → 0.5377).
  - TF-IDF+LR drops slightly (0.5717 → 0.5631).
  - DistilBERT-lite drops slightly (0.6306 → 0.6204).
  - BERTweet-lite remains unchanged (0.2172 → 0.2172).

- **Negation perturbation:**
  - VADER drops moderately (0.5403 → 0.5103).
  - TF-IDF+LR drops slightly (0.5717 → 0.5661).
  - DistilBERT-lite drops moderately (0.6306 → 0.6016).
  - BERTweet-lite remains unchanged (0.2172 → 0.2172).

## Key takeaway
Overall, **DistilBERT-lite** achieved the best Macro-F1 on the original test set and remained relatively stable under emoji/typo perturbations, but it was highly sensitive to hashtag perturbations. **TF-IDF+LR** was particularly stable to emojis and only mildly affected by typos/negation, but it also degraded substantially with hashtags. **VADER** showed the largest sensitivity to emojis and hashtags. **BERTweet-lite** remained unchanged across perturbations, but its Macro-F1 is low overall, suggesting it may not have learned effectively in the current “lite” training setup (or may require different preprocessing/hyperparameters).

## Notes / limitations
- Perturbations are rule-based and may not fully represent real-world noise.
- Transformer models were trained in a CPU-friendly “lite” setup; full GPU training and tuning may improve absolute performance and robustness.