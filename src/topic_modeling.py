from gensim import corpora, models
from preprocessing import preprocess_text
import pandas as pd

data = pd.read_csv("data/grievances.csv")
texts = data['grievance'].apply(preprocess_text)

dictionary = corpora.Dictionary(texts)
corpus = [dictionary.doc2bow(text) for text in texts]

lda_model = models.LdaModel(
    corpus=corpus,
    id2word=dictionary,
    num_topics=5,
    random_state=42
)

for idx, topic in lda_model.print_topics():
    print(f"Topic {idx}: {topic}")
