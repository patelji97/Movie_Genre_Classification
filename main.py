import streamlit as st
import pickle

# Load model & vectorizer
with open("genre_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Streamlit UI
st.title("🎬 Movie Genre Classification App")
st.write("Predict the movie genre from its description!")

# Input text box
movie_description = st.text_area("📝 Enter Movie Description:", height=150)

if st.button("Predict Genre"):
    if movie_description.strip() == "":
        st.warning("Please enter a movie description!")
    else:
        input_tfidf = vectorizer.transform([movie_description])
        prediction = model.predict(input_tfidf)[0]
        st.success(f"Predicted Genre: **{prediction}**")

st.markdown("---")
st.caption("Built with  using Streamlit & Scikit-learn")