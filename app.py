import streamlit as st
import joblib

from preprocesare_medicala import incarcare_date_medicale, preprocesare

from model_medical import predictie_medicala

from optimizare_medicala import CALE_OPTIM, predictie_knn_optimizat

st.set_page_config(page_title="ProstateVision AI", layout="wide")

st.title("ProstateVision AI")
st.subheader("PCA si clasificare probabilistica")

st.warning(
    "Prototip academic antrenat pe BreastMNIST. "
    "Nu este un instrument de diagnostic medical."
)


@st.cache_resource
def incarcare_model():
    return joblib.load(CALE_OPTIM)


@st.cache_data
def incarcare_test():
    date = incarcare_date_medicale()
    return date[2], date[5]


date_model = incarcare_model()

imagini, etichete = incarcare_test()

algoritm = st.selectbox(
    "Algoritm de clasificare", ["KNN optimizat", "Regresie logistica"]
)

tip_prag = st.radio("Prag de clasificare", ["Prag optimizat", "Prag standard (0.5)"])

index = st.slider("Selecteaza imaginea", 0, len(imagini) - 1)

imagine = imagini[index]

st.image(imagine, width=300, clamp=True)

if st.button("Analizeaza imaginea"):

    X = preprocesare(imagine.reshape(1, 64, 64))

    if algoritm == "KNN optimizat":

        P = predictie_knn_optimizat(date_model["knn"], X)[0]

        prag = date_model["prag_knn"]

    else:

        P = predictie_medicala(date_model["model"], X, date_model["temperatura"])[0]

        prag = date_model["prag"]

    if tip_prag == "Prag standard (0.5)":
        prag = 0.5

    predictie = int(P[1] >= prag)

    col1, col2, col3 = st.columns(3)

    col1.metric("Normal / Benign", f"{P[0]:.2%}")
    col2.metric("Malign", f"{P[1]:.2%}")
    col3.metric("Prag", f"{prag:.2%}")

    st.progress(float(P[1]))

    clase = ["Normal / Benign", "Malign"]

    st.write("Clasa prezisa:", clase[predictie])
    st.write("Clasa reala:", clase[etichete[index]])

    if predictie == etichete[index]:
        st.success("Clasificare corecta")
    else:
        st.error("Clasificare incorecta")
