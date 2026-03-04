import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from hmmlearn.hmm import GaussianHMM
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="HMM 10-Year Cycle Monitor")

st.title("🏛️ Monitor de Ciclos de 10 Años (HMM)")
st.markdown("Este modelo analiza una década de datos para identificar regímenes macroeconómicos.")

ticker = st.sidebar.text_input("Ticker", "BTC-USD")
periodo = st.sidebar.selectbox("Periodo", ["10y", "max", "5y"], index=0)
intervalo = st.sidebar.selectbox("Frecuencia", ["1d", "1wk"], index=0)

if st.button("Ejecutar Análisis Histórico"):
    with st.spinner('Procesando una década de datos...'):
        # Descarga
        df = yf.download(ticker, period=periodo, interval=intervalo)
        
        if not df.empty:
            # Cálculo de retornos logarítmicos
            df['Returns'] = np.log(df['Close'] / df['Close'].shift(1))
            X = df[['Returns']].dropna().values
            
            # Entrenamos con 3 estados: Bear, Sideways, Bull
            model = GaussianHMM(n_components=3, covariance_type="full", n_iter=1000, random_state=42)
            model.fit(X)
            
            df.dropna(inplace=True)
            df['State'] = model.predict(X)
            
            # Lógica de nombres basada en la media de retornos
            state_means = df.groupby('State')['Returns'].mean()
            order = state_means.sort_values().index
            names = {
                order[0]: "🔴 CRASH / OSO (Bear)", 
                order[1]: "🟡 ACUMULACIÓN (Sideways)", 
                order[2]: "🟢 EXPLOSIÓN / TORO (Bull)"
            }
            df['Estado_Nom'] = df['State'].map(names)
            
            # Gráfico de alta capacidad (Scattergl para 10 años de datos)
            fig = go.Figure()
            color_map = {
                "🔴 CRASH / OSO (Bear)": "red", 
                "🟡 ACUMULACIÓN (Sideways)": "yellow", 
                "🟢 EXPLOSIÓN / TORO (Bull)": "green"
            }

            # Dibujamos la línea por tramos de color
            for label, col in color_map.items():
                mask = df['Estado_Nom'] == label
                # Leyenda
                fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines', line=dict(color=col), name=label))
            
            # Dibujar línea total usando WebGL para fluidez
            for i in range(len(df)-1):
                fig.add_trace(go.Scattergl(
                    x=df.index[i:i+2], 
                    y=df['Close'].iloc[i:i+2],
                    mode='lines',
                    line=dict(color=color_map[df['Estado_Nom'].iloc[i]], width=1.5),
                    showlegend=False
                ))

            fig.update_layout(
                height=750, 
                template="plotly_dark", 
                title=f"Historial de 10 años para {ticker}",
                yaxis_type="log" # Escala logarítmica es mejor para 10 años
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Resumen de rendimientos
            st.subheader("Rendimiento Promedio por Régimen")
            st.write(df.groupby('Estado_Nom')['Returns'].mean() * 100)
            
            st.success(f"Estado Actual del Mercado: {df['Estado_Nom'].iloc[-1]}")
