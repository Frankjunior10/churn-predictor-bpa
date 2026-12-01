import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Predicción de Churn",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def cargar_componentes():
    preprocessor = joblib.load("preprocessor.pkl")
    modelo = joblib.load("modelo_churn.pkl")
    umbrales = joblib.load("umbrales.pkl")
    return preprocessor, modelo, umbrales

def obtener_umbrales(obj):
    # Compatibilidad con distintos nombres posibles guardados en umbrales.pkl
    if isinstance(obj, dict):
        contacto = (
            obj.get("umbral_operativo")
            or obj.get("umbral_contacto")
            or obj.get("contacto")
            or obj.get("threshold_contact")
            or 0.152
        )
        alto = (
            obj.get("umbral_alto")
            or obj.get("riesgo_alto")
            or obj.get("high")
            or obj.get("threshold_high")
            or 0.50
        )
    else:
        contacto, alto = 0.152, 0.50
    return float(contacto), float(alto)

try:
    preprocessor, modelo, umbrales = cargar_componentes()
    UMBRAL_CONTACTO, UMBRAL_ALTO = obtener_umbrales(umbrales)
except Exception as e:
    st.error("No se pudieron cargar los archivos del modelo.")
    st.code(str(e))
    st.stop()

st.title("Predicción de Fuga de Clientes")
st.caption("Entorno controlado para estimar la probabilidad de churn de un nuevo cliente.")

with st.expander("Criterio de decisión del modelo", expanded=False):
    st.write(
        f"Umbral operativo de contacto: **{UMBRAL_CONTACTO:.3f}** · "
        f"Umbral de riesgo alto: **{UMBRAL_ALTO:.2f}**"
    )

with st.form("form_cliente"):
    st.subheader("Datos del cliente")

    c1, c2, c3 = st.columns(3)

    with c1:
        gender = st.selectbox("Género", ["Female", "Male"])
        senior_citizen = st.selectbox(
            "Adulto mayor", [0, 1],
            format_func=lambda x: "Sí" if x == 1 else "No"
        )
        partner = st.selectbox("Tiene pareja", ["No", "Yes"],
                               format_func=lambda x: "Sí" if x == "Yes" else "No")
        dependents = st.selectbox("Tiene dependientes", ["No", "Yes"],
                                  format_func=lambda x: "Sí" if x == "Yes" else "No")
        tenure = st.number_input("Antigüedad (meses)", min_value=0, max_value=100, value=12, step=1)
        phone_service = st.selectbox("Servicio telefónico", ["Yes", "No"],
                                     format_func=lambda x: "Sí" if x == "Yes" else "No")

    with c2:
        multiple_lines = st.selectbox(
            "Múltiples líneas",
            ["No", "Yes", "No phone service"]
        )
        internet_service = st.selectbox(
            "Servicio de Internet",
            ["DSL", "Fiber optic", "No"]
        )
        online_security = st.selectbox(
            "Seguridad online",
            ["No", "Yes", "No internet service"]
        )
        online_backup = st.selectbox(
            "Backup online",
            ["No", "Yes", "No internet service"]
        )
        device_protection = st.selectbox(
            "Protección de dispositivo",
            ["No", "Yes", "No internet service"]
        )
        tech_support = st.selectbox(
            "Soporte técnico",
            ["No", "Yes", "No internet service"]
        )

    with c3:
        streaming_tv = st.selectbox(
            "Streaming TV",
            ["No", "Yes", "No internet service"]
        )
        streaming_movies = st.selectbox(
            "Streaming de películas",
            ["No", "Yes", "No internet service"]
        )
        contract = st.selectbox(
            "Tipo de contrato",
            ["Month-to-month", "One year", "Two year"]
        )
        paperless_billing = st.selectbox(
            "Facturación electrónica", ["Yes", "No"],
            format_func=lambda x: "Sí" if x == "Yes" else "No"
        )
        payment_method = st.selectbox(
            "Método de pago",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )
        monthly_charges = st.number_input(
            "Cargo mensual",
            min_value=0.0,
            max_value=500.0,
            value=70.0,
            step=0.5
        )
        total_charges = st.number_input(
            "Cargos totales",
            min_value=0.0,
            max_value=50000.0,
            value=840.0,
            step=10.0
        )

    predecir = st.form_submit_button("Predecir riesgo de churn", use_container_width=True)

if predecir:
    nuevo_cliente = pd.DataFrame([{
        "gender": gender,
        "senior_citizen": senior_citizen,
        "partner": partner,
        "dependents": dependents,
        "tenure": tenure,
        "phone_service": phone_service,
        "multiple_lines": multiple_lines,
        "internet_service": internet_service,
        "online_security": online_security,
        "online_backup": online_backup,
        "device_protection": device_protection,
        "tech_support": tech_support,
        "streaming_tv": streaming_tv,
        "streaming_movies": streaming_movies,
        "contract": contract,
        "paperless_billing": paperless_billing,
        "payment_method": payment_method,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges
    }])

    try:
        X_nuevo = preprocessor.transform(nuevo_cliente)
        prob = float(modelo.predict_proba(X_nuevo)[0, 1])
        pred_clase = int(prob >= 0.50)

        if prob < UMBRAL_CONTACTO:
            nivel = "Bajo"
        elif prob < UMBRAL_ALTO:
            nivel = "Medio"
        else:
            nivel = "Alto"

        contactar = prob >= UMBRAL_CONTACTO

        st.divider()
        st.subheader("Resultado de la predicción")

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Probabilidad de churn", f"{prob:.2%}")
        r2.metric("Nivel de riesgo", nivel)
        r3.metric("Predicción (umbral 0.50)", "Churn" if pred_clase == 1 else "No churn")
        r4.metric("Acción sugerida", "Contactar" if contactar else "No contactar")

        if nivel == "Alto":
            st.error("Cliente con riesgo alto de fuga. Priorizar acción de retención.")
        elif nivel == "Medio":
            st.warning("Cliente con riesgo medio. Considerar contacto según capacidad del área.")
        else:
            st.success("Cliente con riesgo bajo. No requiere prioridad de contacto.")

        with st.expander("Ver datos ingresados"):
            st.dataframe(nuevo_cliente, use_container_width=True)

    except Exception as e:
        st.error("Ocurrió un error al realizar la predicción.")
        st.code(str(e))
        st.info(
            "Si el error menciona columnas faltantes o categorías no reconocidas, "
            "envíame la captura y adapto el formulario exactamente al preprocesador."
        )
