import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os

# -----------------------------------------------------------------------------
# 1. CONFIGURACIÓN DE LA PÁGINA Y ESTILOS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="S.I.R.A. - Ingeniería",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS
st.markdown("""
<style>
    .main-header {font-size: 2rem; font-weight: bold; color: #2c3e50; margin-bottom: 20px;}
    .section-header {font-size: 1.5rem; font-weight: bold; color: #34495e; margin-top: 30px; margin-bottom: 10px;}
    .chart-header {font-size: 1.1rem; font-weight: bold; color: #555; text-align: center;}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. GENERACIÓN DE DATOS SIMULADOS (Ajustado: PSU y Años <= 2021)
# -----------------------------------------------------------------------------
def generar_base_ejemplo():
    """Genera archivo CSV con estudiantes simulados coherentes."""
    archivo_ejemplo = "estudiantes_demo_final.csv"
    
    data = {
        "Matriculas": [
            "2021415201",      # Año 2021
            "2020784512",      # Año 2020  
            "2019563289",      # Año 2019
            "2018451278",      # Año 2018
            "2021129834"       # Año 2021
        ],
        "Código de carrera": [3309, 3310, 3318, 3311, 3319],
        # Indicadores Negativos (Mayor valor = Peor)
        "Asignaturas reprobadas": [5, 0, 3, 7, 1], 
        "Semestres de atraso": [4, 0, 2, 6, 0],
        # Indicadores Positivos (Menor valor = Peor)
        "Nivel de motivación": [1.5, 5.0, 3.0, 1.2, 4.2], 
        "Nivel de confianza": [2.0, 5.0, 3.0, 1.5, 4.0],
        "Puntaje PSU": [500, 720, 600, 450, 680] # Cambiado a PSU
    }
    
    df_ejemplo = pd.DataFrame(data)
    df_ejemplo.to_csv(archivo_ejemplo, index=False)
    return archivo_ejemplo

# -----------------------------------------------------------------------------
# 3. MOTOR DE CARGA Y PROCESAMIENTO
# -----------------------------------------------------------------------------
@st.cache_data
def load_data_engine():
    # A. Archivos
    archivo_est = generar_base_ejemplo()
    try:
        mot = pd.read_csv("Cuestionario motivacion academica.csv")
        tes = pd.read_csv("20250718_Titulados_Ed_Superior_2017_WEB.csv", sep=";")
        psu = pd.read_csv("Data_UINN_Facultad.csv", sep=";", decimal=",", header=3)
        usu = pd.read_csv(archivo_est)
    except Exception as e:
        st.error(f"Error cargando bases de datos: {e}")
        return None, None, None, None, None

    # B. Limpieza Histórica
    cod_carr_mot = [3309, 3310, 3311, 3318, 3319]
    mot = mot[mot["Carrera que estudias actualmente"].isin(cod_carr_mot)]

    nomb_carr_tes = ["INGENIERIA CIVIL INDUSTRIAL", "INGENIERIA CIVIL", 
                     "INGENIERIA CIVIL ELECTRICA", "INGENIERIA CIVIL ELECTRONICA", 
                     "INGENIERIA CIVIL INFORMATICA"]
    excepciones_anio = [9995, 9998, 9999, 1900]
    
    tes = tes[(tes["nomb_inst"] == "UNIVERSIDAD DE CONCEPCION") & 
              (tes["nomb_carrera"].isin(nomb_carr_tes)) & 
              (~tes["anio_ing_carr_ori"].isin(excepciones_anio)) & 
              (tes["fecha_obtencion_titulo"] != 19000101)]

    atraso = []
    for i in range(tes.shape[0]):
        init = tes["anio_ing_carr_ori"].iloc[i]
        last = tes["fecha_obtencion_titulo"].iloc[i]
        year = last // 10000
        month = (last % 10000) // 100
        diff = (year - init) * 2
        if month > 6: diff += 1
        atraso.append(max(diff - tes["dur_estudio_carr"].iloc[i], 0))
    tes.insert(len(tes.columns), "Semestres adicionales", atraso)

    cod_carr_uinn = [13072, 13069, 13070, 13071, 13073]
    psu = psu[psu["Código Carrera Nacional"].isin(cod_carr_uinn)]

    # C. Consolidación
    c = mot.columns
    def media(df, col): return df[c[col]].mean()

    reprob, motiv, conf, aband = [], [], [], []
    atr_mean, atr_median = [], []
    punt_mean, punt_median = [], []

    for i in range(5):
        dfa = mot[mot[c[0]] == cod_carr_mot[i]]
        reprob.append(media(dfa, 4))
        motiv.append(media(dfa, 5))
        aband.append(dfa[dfa[c[-1]] == "Sí"].shape[0])
        l_conf = [media(dfa, j) for j in range(8, 16)]
        conf.append(sum(l_conf) / len(l_conf))

        dfb = tes[tes["nomb_carrera"] == nomb_carr_tes[i]]
        atr_mean.append(dfb["Semestres adicionales"].mean())
        atr_median.append(dfb["Semestres adicionales"].median())

        dfc = psu[psu["Código Carrera Nacional"] == cod_carr_uinn[i]]
        punt_mean.append(dfc["Puntaje Ponderado"].mean())
        punt_median.append(dfc["Puntaje Ponderado"].median())

    df_history = pd.DataFrame({
        "Código de carrera": cod_carr_mot,
        "Media de asignaturas reprobadas": reprob,
        "Media de nivel de motivación": motiv,
        "Media de nivel de confianza": conf,
        "Estudiantes que planean abandono": aband,
        "Media semestres adicionales": atr_mean,
        "Mediana semestres adicionales": atr_median,
        "Media puntaje ponderado": punt_mean,
        "Mediana puntaje ponderado": punt_median
    })

    nombres_carreras = {
        3309: "Ing. Civil Industrial", 3310: "Ing. Civil", 
        3311: "Ing. Civil Eléctrica", 3318: "Ing. Civil Electrónica", 
        3319: "Ing. Civil Informática"
    }
    df_history["Carrera"] = df_history["Código de carrera"].map(nombres_carreras)

    # D. Correlación
    df_corr_data = df_history.drop(columns=["Carrera", "Código de carrera"])
    matriz_correlacion = df_corr_data.corr().round(2)

    # E. Riesgo Individual
    mapa_cols = {
        "Asignaturas reprobadas": "Media de asignaturas reprobadas",
        "Nivel de motivación": "Media de nivel de motivación",
        "Nivel de confianza": "Media de nivel de confianza",
        "Puntaje PSU": "Media puntaje ponderado", # Mapeo actualizado a PSU
        "Semestres de atraso": "Media semestres adicionales"
    }
    negativos = ["Asignaturas reprobadas", "Semestres de atraso"]
    positivos = ["Nivel de motivación", "Nivel de confianza", "Puntaje PSU"]
    
    indices_riesgo = []
    for idx, row in usu.iterrows():
        cod = row["Código de carrera"]
        ref = df_history[df_history["Código de carrera"] == cod]
        if ref.empty:
            indices_riesgo.append(0)
            continue
        puntos_riesgo = 0
        total = 0
        for col_usu, col_hist in mapa_cols.items():
            if col_usu in usu.columns:
                val_est = row[col_usu]
                val_ref = ref[col_hist].values[0]
                if col_usu in negativos and val_est > val_ref: puntos_riesgo += 1
                elif col_usu in positivos and val_est < val_ref: puntos_riesgo += 1
                total += 1
        indices_riesgo.append(puntos_riesgo / total if total > 0 else 0)

    usu["Índice de Riesgo"] = indices_riesgo
    usu["Carrera"] = usu["Código de carrera"].map(nombres_carreras)
    
    return df_history, matriz_correlacion, usu, archivo_est, nombres_carreras

# --- Carga ---
df_hist, corr_matrix, df_alumnos, nombre_archivo, nombres_map = load_data_engine()

# -----------------------------------------------------------------------------
# 4. INTERFAZ GRÁFICA
# -----------------------------------------------------------------------------

st.markdown('<div class="main-header">S.I.R.A.</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Sistema de Identificación de Riesgo Académico</div>', unsafe_allow_html=True)

if df_hist is not None:
    
    # --- SECCIÓN 1: PANORAMA GENERAL ---
    st.markdown('<div class="section-header">1. Panorama Histórico por Carrera</div>', unsafe_allow_html=True)
    
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.subheader("Rendimiento y Motivación")
        cols_acad = ["Carrera", "Media de asignaturas reprobadas", "Media de nivel de motivación", 
                     "Media de nivel de confianza", "Estudiantes que planean abandono"]
        st.dataframe(df_hist[cols_acad], use_container_width=True)
        
    with col_t2:
        st.subheader("Ingreso y Egreso (Detalle)")
        cols_stats = ["Carrera", "Media semestres adicionales", "Mediana semestres adicionales", 
                      "Media puntaje ponderado", "Mediana puntaje ponderado"]
        st.dataframe(df_hist[cols_stats], use_container_width=True)

    # --- SECCIÓN 2: VISUALIZACIONES ---
    st.markdown('<div class="section-header">2. Comparativa Visual de Indicadores</div>', unsafe_allow_html=True)
    carreras_label = df_hist["Carrera"]
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="chart-header">Media Asignaturas Reprobadas (Riesgo)</div>', unsafe_allow_html=True)
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        ax1.bar(carreras_label, df_hist["Media de asignaturas reprobadas"], color="#e74c3c", edgecolor="black")
        plt.xticks(rotation=20, ha='right', fontsize=9)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        st.pyplot(fig1)

    with col2:
        st.markdown('<div class="chart-header">Nivel de Motivación Promedio (Protector)</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.bar(carreras_label, df_hist["Media de nivel de motivación"], color="#3498db", edgecolor="black")
        plt.xticks(rotation=20, ha='right', fontsize=9)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        st.pyplot(fig2)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="chart-header">Atraso Curricular (Semestres)</div>', unsafe_allow_html=True)
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        ax3.bar(carreras_label, df_hist["Media semestres adicionales"], color="#e67e22", edgecolor="black")
        plt.xticks(rotation=20, ha='right', fontsize=9)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        st.pyplot(fig3)

    with col4:
        st.markdown('<div class="chart-header">Puntaje de Ingreso Promedio (PSU)</div>', unsafe_allow_html=True)
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        ax4.bar(carreras_label, df_hist["Media puntaje ponderado"], color="#2ecc71", edgecolor="black")
        plt.xticks(rotation=20, ha='right', fontsize=9)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        st.pyplot(fig4)

    st.markdown("---")

    # --- SECCIÓN 3: CORRELACIONES ---
    st.markdown('<div class="section-header">3. Matriz de Correlación Estadística</div>', unsafe_allow_html=True)
    
    c_corr1, c_corr2 = st.columns([1, 1.5])
    with c_corr1:
        st.write("Coeficientes de Pearson:")
        st.dataframe(corr_matrix, use_container_width=True, height=400)

    with c_corr2:
        st.write("Mapa de Calor de Relaciones:")
        fig_corr, ax_corr = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, cbar_kws={'label': 'Correlación'})
        st.pyplot(fig_corr)

    st.markdown("---")

    # --- SECCIÓN 4: DETECTOR DE RIESGO ---
    st.markdown(f'<div class="section-header">4. Análisis de Estudiantes (Archivo: {nombre_archivo})</div>', unsafe_allow_html=True)
    
    umbral = st.slider("Filtrar estudiantes con Índice de Riesgo superior a:", 0.0, 1.0, 0.0, 0.1)
    df_filtrado = df_alumnos[df_alumnos["Índice de Riesgo"] >= umbral]

    def color_risk(val):
        if val >= 0.8: return 'background-color: #ff9999; color: black; font-weight: bold'
        if val >= 0.4: return 'background-color: #ffcccc; color: black'
        if val == 0: return 'background-color: #ccffcc; color: green'
        return ''

    st.dataframe(
        df_filtrado.style.map(color_risk, subset=["Índice de Riesgo"])
                   .format({"Índice de Riesgo": "{:.2%}"}),
        use_container_width=True
    )   