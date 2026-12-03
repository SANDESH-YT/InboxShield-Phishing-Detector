# Dataset

The dataset files are not stored on GitHub because they are large (about
52 MB) and belong to the Kaggle author.

1. Download **Phishing_Email.csv** from Kaggle:
   https://www.kaggle.com/datasets/subhajournal/phishingemails
2. Put it in this `data/` folder.
3. From the project folder, run `python clean_data.py` to make `cleaned_emails.csv`.

The trained model is already in `model/`, so the website (`python app.py`)
works even without the dataset. Only the `/data` page and the training
scripts need it.
