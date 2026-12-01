"""Web demo: streamlit run app.py"""
import pandas as pd
import streamlit as st

from src.predict import load_model, predict

st.set_page_config(page_title="News Article Clustering")
st.title("News Article Clustering")
st.caption("Educational demo: K-Means on TF-IDF + PCA, trained on BBC News articles from 2004-2005.")

try:
    model = st.cache_resource(load_model)()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

text = st.text_area("Paste a news article", height=220)
if st.button("Find topic", type="primary"):
    topic, distances = predict(text, model)
    if topic is None:
        st.warning("Enter a longer English news text.")
    else:
        st.success(f"Topic: {topic.title()}")
        st.write("Distance to each cluster centre (smaller is closer):")
        st.dataframe(pd.Series(distances, name="distance").sort_values())
    st.caption("Every text is forced into one of five topics, even if none of them fits.")
