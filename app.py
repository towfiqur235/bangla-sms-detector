import re
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def clean(t):
    t = re.sub(r"https?://\S+|www\.\S+", " URLTOKEN ", t)
    t = re.sub(r"(\+?88|\+?৮৮)?[0০][1১]\d{9}", " PHONETOKEN ", t)
    t = re.sub(r"\d[\d,]*", " NUMTOKEN ", t)
    return re.sub(r"[।,.!?;:()\"'-]", " ", t)


@st.cache_resource
def train():
    df = pd.read_csv("sms_6000.csv")
    X = df["text"].apply(clean)
    X_train, X_test, y_train, y_test = train_test_split(
        X, df["label"], test_size=0.2, stratify=df["label"], random_state=42)
    tfidf = TfidfVectorizer(token_pattern=r"\S+")
    model = LogisticRegression()
    model.fit(tfidf.fit_transform(X_train), y_train)
    acc = accuracy_score(y_test, model.predict(tfidf.transform(X_test)))
    return tfidf, model, acc, len(X_test)


tfidf, model, acc, n_test = train()

st.title("ভুয়া SMS শনাক্তকারী")
st.metric("মডেলের Accuracy", f"{acc:.0%}")
st.caption(f"{n_test}টি test মেসেজের উপর মাপা")

text = st.text_area("মেসেজটি লিখুন")

if st.button("পরীক্ষা করুন"):
    vec = tfidf.transform([clean(text)])
    if vec.nnz == 0:
        st.warning("কোনো চেনা শব্দ পাওয়া যায়নি। অন্য মেসেজ লিখুন।")
    else:
        p = model.predict_proba(vec)[0][1]
        if p >= 0.5:
            st.error(f"প্রতারণা হতে পারে (সম্ভাবনা {p:.0%})")
        else:
            st.success(f"সাধারণ মেসেজ মনে হচ্ছে (সম্ভাবনা {1 - p:.0%})")

        words = tfidf.get_feature_names_out()
        scores = vec.toarray()[0] * model.coef_[0]
        top = [words[i] for i in scores.argsort()[::-1][:5] if scores[i] > 0]
        if top:
            st.write("সন্দেহজনক শব্দ:", ", ".join(top))
