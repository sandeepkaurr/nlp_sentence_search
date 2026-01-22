import numpy as np
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords , wordnet
from nltk.stem import WordNetLemmatizer

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
sentences = [
    "I love machine learning",
    "NLP is a part of artificial intelligence",
    "BERT is used for embeddings",
    "Dogs are friendly animals",
    "I enjoy learning new technologies"
]
stop_word=set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text=text.lower()
    words=word_tokenize(text)
    words=[lemmatizer.lemmatize(w) for w in words if w.isalnum() and w not in stop_word]
    return ' '.join(words)
preprocessed_sentences=[preprocess(s) for s in sentences]
model = SentenceTransformer("all-MiniLM-L6-v2")
sentence_embeddings = model.encode(preprocessed_sentences)
query='What is NLP?'
query_processed=preprocess(query)
query_embeding=model.encode(query_processed)
query_embeding = query_embeding.reshape(1, -1)
similarities=cosine_similarity(query_embeding,sentence_embeddings)
best_match_index = similarities.argmax()
# argmax=index of most similar sentence
print("User query:", query)
print("Best match:", sentences[best_match_index])
