# Toxic Comments Classifier

A Flask web app that scores a comment for six kinds of toxicity: toxic, severe toxic, obscene, threat, insult and identity hate.

Each category has its own TF-IDF vocabulary and trained model, stored as `.pkl` files. I built it in 2021 during a machine learning internship at Technocolabs. It was hosted on Heroku, and that deployment is no longer online.

## Run it

```bash
pip install -r requirements.txt
FLASK_APP=Web_app.py flask run
```

| Path | Contents |
|---|---|
| `Web_app.py` | Flask app |
| `Model.ipynb` | Model training |
| `templates/Home.html` | Web page |
