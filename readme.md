# MovieLens recommender system

[FA2.ipynb](FA2.ipynb) compares four ways to predict how a user will rate a movie. It also tests how well each model ranks movies the user rated highly. In the saved run, **item-based nearest neighbors performed best on all three metrics**.

## Run the notebook

From the project directory, install the dependencies in a Python environment and launch JupyterLab.

```bash
python -m pip install jupyterlab kagglehub numpy pandas "scikit-learn>=1.4"
python -m jupyter lab FA2.ipynb
```

Choose one of the following data sources.

- **MovieLens on Kaggle** — Run both cells in order. The first downloads the [Kaggle dataset](https://www.kaggle.com/datasets/abhikjha/movielens-100k). The second reads a fixed path, `/kaggle/input/movielens-100k/ml-latest-small/ratings.csv`.
- **MovieLens locally** — Run the first cell, then replace the `pd.read_csv` line inside the second cell's `try` block with the two lines below. Keep both lines indented and run the second cell.
- **Offline demo** — Skip the first cell and run the second as written. If the fixed CSV path is missing, the notebook prints a warning and generates synthetic ratings for 200 users and 150 movies.

```python
    from pathlib import Path
    df = pd.read_csv(Path(path) / "ml-latest-small" / "ratings.csv")
```

Check for the synthetic data warning before comparing your scores with the saved results. A successful download alone does not guarantee that the second cell found the CSV.

## Experiment

The notebook maps user and movie IDs to consecutive indices and randomly splits ratings into 80% training and 20% test data using seed 42. All four models predict the same held-out ratings.

| Model | How it predicts a rating |
| --- | --- |
| Item mean | Uses the movie's average training rating, falling back to the global average for unseen movies. |
| Bias only | Adjusts the global average for the user's rating habits and the movie's popularity as measured by ratings. |
| Item-KNN | Uses up to 20 similar movies the user has rated. Cosine similarity is computed after subtracting each user's average rating. |
| Biased matrix factorization | Adds 20 learned factors for each user and movie to the bias model to capture individual preferences. |

Both bias-based models train with stochastic gradient descent for 25 epochs, with a learning rate of 0.007 and regularization of 0.05.

## Saved notebook results

| Model | RMSE ↓ | MAE ↓ | NDCG@10 ↑ |
| --- | ---: | ---: | ---: |
| Item mean | 0.9820 | 0.7600 | 0.7913 |
| Bias only | 0.8767 | 0.6697 | 0.8010 |
| Item-KNN | **0.8693** | **0.6567** | **0.8130** |
| Biased matrix factorization | 0.8711 | 0.6657 | 0.8041 |

**MAE** measures the average absolute error in rating points. **RMSE** gives larger errors more weight. Lower values are better for both.

**NDCG@10** rewards placing highly rated movies near the top of each user's ranking. Higher is better. The notebook ranks only held-out movies for users with at least two test ratings, so this score measures ranking quality within that set rather than across the full catalog.
