import matplotlib.pyplot as plt
from gensim.models import CoherenceModel


def plot_topics(lda_model):
    topics = lda_model.show_topics(formatted=False)
    topic_words = [word for topic in topics for word, _ in topic[1]]

    plt.figure()
    plt.bar(range(len(topic_words)), [1] * len(topic_words))
    plt.title("LDA Topic Keywords")
    plt.show()
