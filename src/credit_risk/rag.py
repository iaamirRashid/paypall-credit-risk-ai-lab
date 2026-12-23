from pathlib import Path
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
def chunks(text): return [x.strip() for x in re.split(r"\n(?=## )",text) if x.strip()]
class PolicyRetriever:
    def __init__(self,path):
        self.docs=chunks(Path(path).read_text(encoding="utf-8"))
        self.vectorizer=TfidfVectorizer(stop_words="english",ngram_range=(1,2))
        self.matrix=self.vectorizer.fit_transform(self.docs)
    def retrieve(self,query,top_k=3):
        scores=cosine_similarity(self.vectorizer.transform([query]),self.matrix).ravel()
        order=scores.argsort()[::-1][:top_k]
        return [{"text":self.docs[i],"score":float(scores[i]),
          "section":self.docs[i].splitlines()[0].lstrip("# ").strip()} for i in order if scores[i]>0]
