import joblib
import numpy as np
import streamlit as st
from sklearn.datasets import load_iris

st.set_page_config(page_title ="Iris Classifier", page_icon="🌷️")
st.title("🌷️ Iris Species Classifier")


@st.cache_resource
def load_model():
    return joblib.load("iris_model.pkl")


model = load_model()
target_names = load_iris().target_names

st.sidebar.header("Input Features (cm)")
sepal_length = st.sidebar.slider("Sepal length", 4.0, 8.0, 5.4)
sepal_width = st.sidebar.slider("Sepal width", 2.0, 4.5, 3.4)
petal_length = st.sidebar.slider("Petal length", 1.0, 7.0, 1.3)
petal_width = st.sidebar.slider('Petal width', 0.1, 2.5, 0.2)

if st.sidebar.button("Predict", type="primary"):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    pred = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    
    st.subheader("Prediction")
    st.success(f"**{target_names[pred].capitalize()}**")
    
    st.subheader("Class Probabilities")
    st.bar_chart({name: [p] for name, p in zip(target_names, proba)})

else:
    st.info("Adjust the sliders in the sidebar and click the predict button")