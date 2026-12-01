import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.impute import KNNImputer

st.set_page_config(page_title="Data Cleaning Lab", layout="wide")
st.title("🧹 Laboratorio de Preparación and Limpieza de Datos")

uploaded = st.file_uploader("Cargue un archivo CSV", type=['csv'])

if uploaded:
    df = pd.read_csv(uploaded)

    st.sidebar.header('Configuración')

    cols_drop = st.sidebar.multiselect('Columnas a eliminar', df.columns.tolist())
    df = df.drop(columns=cols_drop, errors='ignore')

    texto_num = {
        'Uno':1,'Dos':2,'Tres':3,'Cuatro':4,'Cinco':5,
        'Dos punto cinco':2.5,'Tres punto cinco':3.5,'Cuatro punto cinco':4.5
    }

    df = df.replace(texto_num)

    for c in df.columns:
        try:
            df[c] = pd.to_numeric(df[c])
        except:
            pass

    metodo = st.sidebar.selectbox('Imputación',['Media','Mediana','Moda','KNN'])

    num_cols = df.select_dtypes(include=np.number).columns

    if metodo=='Media':
        for c in num_cols:
            df[c]=df[c].fillna(df[c].mean())
    elif metodo=='Mediana':
        for c in num_cols:
            df[c]=df[c].fillna(df[c].median())
    elif metodo=='Moda':
        for c in df.columns:
            df[c]=df[c].fillna(df[c].mode().iloc[0] if not df[c].mode().empty else None)
    else:
        if len(num_cols)>0:
            imp=KNNImputer(n_neighbors=5)
            df[num_cols]=imp.fit_transform(df[num_cols])

    tratamiento = st.sidebar.selectbox('Atípicos',['Ninguno','IQR','Percentil'])

    if tratamiento!='Ninguno':
        for c in num_cols:
            if tratamiento=='IQR':
                q1=df[c].quantile(0.25)
                q3=df[c].quantile(0.75)
                iqr=q3-q1
                li=q1-1.5*iqr
                ls=q3+1.5*iqr
                df[c]=df[c].clip(li,ls)
            else:
                li=df[c].quantile(0.01)
                ls=df[c].quantile(0.99)
                df[c]=df[c].clip(li,ls)

    st.subheader('KPIs')
    c1,c2,c3,c4=st.columns(4)
    c1.metric('Registros',len(df))
    c2.metric('Columnas',len(df.columns))
    c3.metric('Nulos restantes',int(df.isna().sum().sum()))
    c4.metric('Duplicados',int(df.duplicated().sum()))

    st.subheader('Vista de datos')
    st.dataframe(df, use_container_width=True)

    st.subheader('Valores faltantes')
    miss=df.isna().sum().reset_index()
    miss.columns=['columna','faltantes']
    st.plotly_chart(px.bar(miss,x='columna',y='faltantes'), use_container_width=True)

    if len(num_cols)>0:
        variable=st.selectbox('Variable numérica', num_cols)

        st.plotly_chart(px.histogram(df,x=variable), use_container_width=True)
        st.plotly_chart(px.box(df,y=variable), use_container_width=True)

        corr=df[num_cols].corr(numeric_only=True)
        st.plotly_chart(px.imshow(corr,text_auto=True), use_container_width=True)

    cat_cols=df.select_dtypes(exclude=np.number).columns
    if len(cat_cols)>0:
        cat=st.selectbox('Variable categórica',cat_cols)
        conteo=df[cat].value_counts().reset_index()
        conteo.columns=[cat,'conteo']
        st.plotly_chart(px.bar(conteo,x=cat,y='conteo'), use_container_width=True)

    csv=df.to_csv(index=False).encode('utf-8')
    st.download_button('Descargar dataset limpio',csv,'dataset_limpio.csv','text/csv')
else:
    st.info('Arrastre un CSV o selecciónelo desde su equipo.')
