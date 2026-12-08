# 🔮 Will this GitHub project still be alive in a year?

A machine-learning model that looks only at the **first 90 days** of a GitHub repository (how many commits, how many people, how regularly they work, whether the pace fades) and predicts whether it will still receive commits between **month 6 and month 18** of its life.

The idea comes from my thesis on analysing Git histories, turned into a prediction problem on **real data** collected from the public GitHub API.

![Share of projects still alive by early activity](docs/survival_by_commits.png)

---

## 📊 Results

Data: **1,001 random public repositories** created in 2019 (3 to 30 stars, not forks, at least one commit in the first 90 days). 40% are still alive in the target window.

The models are trained on the repositories created **before 1 September 2019** (619) and judged on the ones created **after** it (382), which is stricter than a random split.

| Model | Test AUC (95% interval) |
|---|---|
| Always the most common answer | 0.50 |
| Logistic regression | **0.70** [0.64, 0.75] |
| Random forest | 0.70 [0.64, 0.75] |
| Gradient boosting | 0.67 [0.62, 0.73] |

(AUC: 0.5 = guessing, 1.0 = perfect. The three real models are statistically indistinguishable: the intervals overlap.)

**What it says**
- Early activity does tell something, but not much: a model is right about 70% of the time when asked to rank a surviving project above a dead one. It is **not** a tool to bet on a single project.
- The clearest pattern: projects with 1-2 commits in 90 days are alive 20% of the time, with 26 or more commits 60%.
- The feature that matters most is `span_days`, the time between the first and the last commit of the first 90 days. For half of the dead projects the first 90 days of commits fit in less than 4 days (typically a one-off upload), against about 6 weeks for the survivors (medians). Being an organisation, the length of commit messages and the number of active days follow, far behind.
- The model chosen by cross-validation (training data only, never the test set) is the logistic regression: the simplest one is as good as the complex ones.

---

## 🧠 How it works

- `collect.py` draws random one-hour windows of 2019 from the GitHub search, takes up to 4 repositories from each, downloads their commits of the first 90 days and checks whether there is at least one commit between day 180 and day 545. It saves each repository as soon as it is done (resumable) and keeps **only aggregate numbers about the commits: no author names, no e-mails** (the public `owner/repository` name is kept to identify each row).
- `features.py` turns the commits into 12 numbers (count, active days, authors, longest pause, share of weekend commits, share in the last 30 days, …).
- `model.py` compares 4 models, with 5-fold cross-validation on the training set, an interval for the test AUC (bootstrap), and the importance of each feature (shuffle it and see how much the AUC drops).

---

## 📂 Project Structure

- **repo_survival/** – collection, features, model
- **data/repos.csv** – the dataset (one row per repository: public name + aggregate numbers)
- **docs/** – plots and `results.json`
- **tests/** – 12 automated tests (the model test uses invented data: with a real signal it must find it, with pure noise it must not look good)

---

## 💡 How to Run

```bash
git clone <this repository>
cd Repo_Survival_ML
python3 -m venv .venv && source .venv/bin/activate
pip install pandas scikit-learn matplotlib

python -m repo_survival train                       # models, plots and numbers from data/repos.csv (about 30 s)
python -m unittest discover -s tests -v

# optional: collect new data (a GitHub token gives 5,000 requests/hour instead of 60)
export GITHUB_TOKEN=...   # then: python -m repo_survival collect --repos 1000
```

---

## ⚠️ Limits

- **Biased sample**: only repositories with 3-30 stars, created in 2019. Projects nobody ever starred are not here, and very popular ones either.
- **"Alive" means one commit** (by anyone, even automatic) in the target window on the default branch. It does not mean "used" or "healthy".
- Commits are read in a single API page: repositories with 100 or more commits in 90 days are all counted as 100 (61 of 1,001).
- Associations, not causes: the model predicts, it does not explain why projects die.
- One dataset, one seed.

---

## 📌 Possible next steps

1. Check the same model on another year (2020 or 2021) to see if it still works
2. Add information from the first week only (an "early warning")
3. Explain single predictions (SHAP)

---

## 📬 Contact & Collaboration

For questions, suggestions, or collaborations on this or **other larger projects**, feel free to reach out:

📧 **luca.linari@gmail.com**
