# UMTennis · Machine learning & API

**Estimate the probability of winning an ATP singles match using only information available before play.**

[Live demo](https://prediction.umtennis.workers.dev) · [Web](https://github.com/umutaylcn/UMTennis) · [Mobile](https://github.com/umutaylcn/UMTennis-mobile) · [ML pipeline & API](https://github.com/umutaylcn/umtennis-api)

On the 2023–2025 test set, UMTennis predicted **174 more winners** than always picking the higher-ranked ATP player. It also reduced log loss from **0.631 to 0.608** compared with general Elo. The two comparisons use different samples, detailed below.

## Model selection

The [data audit](notebooks/01_data_audit.ipynb) covered 148,669 match records from 1981 through part of 2026. Of those, 120,917 completed matches met the modeling criteria. The pipeline builds **119 pre-match features**, including surface-specific Elo, rolling form and head-to-head records.

The [modeling notebook](notebooks/03_modeling.ipynb) compared logistic regression, a decision tree, random forest, XGBoost and a neural network using **five expanding-window folds**. Training began in 1990. Validation moved forward in four-year blocks from 2003–2006 to 2019–2022. The primary selection metric was **log loss** because it penalizes confident errors more heavily than uncertain ones.

The selected ensemble averages the two models' probabilities:

```text
P(Player 1 wins) = 0.60 × P(XGBoost) + 0.40 × P(Logistic Regression)
```

## Historical evaluation

| Evaluation | Accuracy | ROC-AUC | Log loss ↓ | Brier score ↓ |
| --- | ---: | ---: | ---: | ---: |
| General Elo · 2023–2025 | 64.32% | 0.705 | 0.631 | 0.220 |
| Ensemble · 2023–2025 | 66.19% | 0.726 | 0.608 | 0.211 |
| Ensemble · partial 2026 backtest | 65.96% | 0.733 | 0.602 | 0.208 |

On 7,892 held-out matches, the ensemble improved accuracy by **1.88 percentage points** over general Elo and reduced log loss from 0.631 to 0.608. These are historical evaluations, not the continuously changing Results page. The [fitted model configuration](models/ensemble_config.json) records a later training window than the held-out experiment.

[Evaluation report](reports/evaluation_report.json) · [Elo experiments](reports/elo_tuning_cv_summary.csv) · [Dual Elo comparison](reports/dual_elo_cv_summary.csv)

## ATP ranking baseline

The baseline picks the player with the lower numerical ATP rank **at match time**. Twenty test matches lacked a rank for one player. Removing those matches from both methods leaves **7,872 paired predictions**. The ranking rule gives a winner, not a probability, so this comparison uses accuracy.

| Season | Matches | ATP rank: correct | UMTennis: correct | Extra correct picks |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 2,661 | 1,689 (63.47%) | 1,753 (65.88%) | +64 |
| 2024 | 2,652 | 1,688 (63.65%) | 1,763 (66.48%) | +75 |
| 2025 | 2,559 | 1,657 (64.75%) | 1,692 (66.12%) | +35 |
| **Total** | **7,872** | **5,034 (63.95%)** | **5,208 (66.16%)** | **+174** |

The net gain was **2.21 percentage points**. The methods disagreed on 1,404 matches: UMTennis was right on 789 and the ranking rule was right on 615.

<details>
<summary>Calculate the paired comparison in the modeling notebook</summary>

Run this after the held-out evaluation using its original `test_data` and `test_probability`, not the later production fit. A target of 1 means Player 1 won.

```python
rank1, rank2 = test_data["p1_rank"], test_data["p2_rank"]
eligible = rank1.gt(0) & rank2.gt(0) & rank1.ne(rank2)
p1_won = test_data["target"].eq(1)
paired = pd.DataFrame({
    "year": test_data["source_year"],
    "atp": rank1.lt(rank2).eq(p1_won),
    "model": p1_won.eq(np.asarray(test_probability) >= 0.5),
}).loc[eligible]

print(paired.groupby("year")[["atp", "model"]].agg(["size", "sum", "mean"]))
print(paired[["atp", "model"]].mean())
print(pd.crosstab(paired.atp, paired.model))
```

</details>

## From a result row to a prediction

Historical records put the winner first. A model trained on that order could predict perfectly without learning tennis. The pipeline randomly assigns players to either side and uses a binary target indicating whether Player 1 won.

1. **Reconstruct state.** Process results in chronological order. Read both players' ratings, form and head-to-head records before applying the current outcome.
2. **Build 119 features.** Combine overall and surface Elo with ATP rank, ranking points, recent form, opponent history, player attributes and tournament context.
3. **Score a fixture.** Resolve player identities, assemble the same inputs for the fitted pipelines and combine their win probabilities.
4. **Evaluate the saved pick.** Match the pre-match record to the eventual winner. A historical result without a recorded prediction can update player history without becoming a scored pick.

[State engine](src/tennis_ai/state_engine.py) · [Player matching](src/tennis_ai/player_matching.py) · [Inference](src/tennis_ai/inference.py) · [Prediction history](src/tennis_ai/prediction_history.py)

## Research notebooks

| Notebook | Question |
| --- | --- |
| [01 · Data audit](notebooks/01_data_audit.ipynb) | Which seasons, surfaces and match statuses have usable data? |
| [02 · Feature engineering](notebooks/02_feature_engineering.ipynb) | What was known about each player before the match? |
| [03 · Modeling](notebooks/03_modeling.ipynb) | How do the baselines, individual models and ensemble compare over time? |
| [04 · Inference](notebooks/04_inference_pipeline.ipynb) | How does a fixture become a pair of win probabilities? |

## Run locally

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest
python -m uvicorn tennis_ai.api:app --app-dir src --reload
```

Check [local service health](http://127.0.0.1:8000/api/health). For a local demo with no scheduled matches, set `$env:USE_MOCK_FIXTURES = "1"` before starting the server. Keep demo fixtures out of production.

## API access

The public web and mobile apps read precomputed snapshots from Cloudflare. Opening a match does not trigger a new model run or a request to the fixture provider.

| GET route | Access | Response |
| --- | --- | --- |
| `/api/health` | Public | Service and cache readiness |
| `/api/matches` | Private | Cached upcoming fixtures |
| `/api/matches/{match_id}/prediction` | Private | Match probabilities and pre-match statistics |
| `/api/previous-matches` | Private | Archived predictions and results; optional `limit` from 1 to 250 |

The [FastAPI routes](src/tennis_ai/api.py) read `UMTENNIS_API_TOKEN` from the server environment. Without it, private routes return 404. When configured, they require `Authorization: Bearer <token>` and return 401 for invalid credentials. Provider refreshes use a separate `LIVE_TENNIS_API_KEY`. Never embed either secret in client code. See [.env.example](.env.example) for configuration names.

## Data attribution and licensing

Historical tennis data was compiled by [Jeff Sackmann](https://github.com/JeffSackmann/tennis_atp) and obtained through the [Aneeshers archive](https://github.com/Aneeshers/tennis-sackmann-archive). Those datasets remain licensed under **CC BY-NC-SA 4.0** and are used here for a non-commercial educational project.

Project source code is released under the MIT License. Dataset files and dataset-derived artifacts are excluded from the MIT grant and retain their original licensing conditions. See [LICENSE](LICENSE).

## Disclaimer

UMTennis predictions are probabilistic research outputs, not guaranteed outcomes or financial advice.

## Author

Developed by [Umut Ali Yalçın](https://github.com/umutaylcn).
