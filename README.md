# Toxic Comments Classifier

A Flask web app that scores a comment for six kinds of toxicity: toxic, severe toxic, obscene, threat, insult and identity hate.

I built it in 2021 during a machine learning internship at Technocolabs. It was hosted on Heroku, and that deployment is no longer online.

## How it works

Each category is a separate yes/no problem with its own TF-IDF vectorizer and its own random forest (100 trees). The app passes the comment through all six pairs and shows a probability between 0 and 1 for each.

The training file has 159,571 labelled comments, of which 9.6% are toxic. The classes are unbalanced, so the notebook trains each category on a smaller subset: an even split for toxic, severe toxic, obscene and insult, and 20% positive comments for threat and identity hate.

## Results

`Model.ipynb` compares six classifiers on a 30% held-out part of each subset. F1 scores for the two strongest:

| Category | Linear SVM | Random forest |
|---|---:|---:|
| Toxic | 0.876 | 0.838 |
| Severe toxic | 0.926 | 0.935 |
| Obscene | 0.921 | 0.909 |
| Insult | 0.903 | 0.884 |
| Threat | 0.787 | 0.796 |
| Identity hate | 0.798 | 0.768 |

The app uses random forests, retrained on each full subset. These scores come from the rebalanced subsets, so they do not show how the models perform on the original class mix.

## Run it

The notebook was run on Python 3.7, and `requirements.txt` pins package versions from that time. Start the app from the repository root, because the model paths are relative to it.

```bash
pip install -r requirements.txt
FLASK_APP=Web_app.py flask run
```

The saved models were written with scikit-learn 0.24.1, while `requirements.txt` pins 0.23.2, so scikit-learn may warn about the version when it loads them.

To retrain, put the labelled `train.csv` (not included) next to `Model.ipynb`. The notebook also needs seaborn and wordcloud, and it overwrites the files in `models/`.

## Layout

| Path | Contents |
|---|---|
| `Web_app.py` | Flask app |
| `templates/Home.html` | Web page |
| `models/` | One vectorizer (`*_vect.pkl`) and one random forest (`*_model.pkl`) per category |
| `Model.ipynb` | Data exploration, model comparison and training |
| `Procfile`, `requirements.txt`, `nltk.txt`, `nltk_data/` | Heroku deployment files |
| `tcc_test.yml` | Conda environment |
