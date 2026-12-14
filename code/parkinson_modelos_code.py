# %% [markdown]
# # Modelos de detección de cambios en biomarcadores vocales
# 
# **TFM: detección personalizada de cambios longitudinales en pacientes con enfermedad de Parkinson.**
# 
# Este cuaderno implementa y compara los enfoques de los apartados 4.2, 4.3 y 4.4 de la memoria:
# 
# - **M1a:** referencia estadística poblacional.
# - **M1b:** Isolation Forest poblacional sin PCA.
# - **M1c:** Isolation Forest poblacional con PCA.
# - **M2:** referencia estadística personalizada por paciente y biomarcador.
# - **M3:** normalización individual, PCA compartida e Isolation Forest independiente por paciente.
# - **M3-control:** Isolation Forest poblacional sobre la misma representación PCA normalizada individualmente que M3, para aislar el efecto de personalizar el detector.
# 
# ## Decisiones metodológicas incorporadas
# 
# - La unidad de análisis es **paciente-día**: cada fila de `df_diario` representa las medias de las grabaciones de una persona durante una jornada.
# - El panel principal común contiene **14 biomarcadores**. Se excluyen `Jitter:DDP` y `Shimmer:DDA` por su redundancia algebraica práctica con `Jitter:RAP` y `Shimmer:APQ3`.
# - El periodo basal principal es de **10 jornadas registradas por paciente**.
# - Todos los modelos principales utilizan el mismo panel de 14 biomarcadores y las mismas jornadas de evaluación.
# - La calibración utiliza validación interna *leave-one-baseline-session-out*: cada una de las diez jornadas basales se reserva una vez y se puntúa con un modelo que no la ha utilizado para entrenar.
# - M1 se calibra con una distribución poblacional; M2 y M3 se calibran con distribuciones específicas por paciente. No se mezclan las puntuaciones brutas de detectores individuales.
# - La calibración binaria de M3 se aplica a la configuración principal de tres componentes y semilla 42; las otras semillas se emplean para estudiar la estabilidad de las puntuaciones continuas.
# - Las puntuaciones calibradas son **índices empíricos de rareza**, no probabilidades clínicas ni garantías conformales exactas, debido a la dependencia temporal y al reducido número de jornadas basales.
# - Los modelos, escaladores, referencias, PCA, calibraciones y configuraciones se guardan para permitir su reutilización y reproducibilidad.
# 
# **Importante:** las detecciones representan desviaciones estadísticas respecto al periodo basal; no constituyen anomalías clínicas confirmadas ni diagnósticos de progresión de Parkinson.
# 
# 
# **Exportación:** el cuaderno genera un único Excel definitivo después de completar la calibración OOF. La celda de verificación comprueba que las hojas de M3 no estén vacías.

# %% [markdown]
# ## 0. Preparación del entorno
# 
# Ejecuta esta celda si las bibliotecas todavía no están instaladas en tu entorno. En Jupyter, `%pip` instala los paquetes en el entorno asociado al kernel.

# %%
%pip install numpy pandas scikit-learn statsmodels openpyxl matplotlib joblib

# %% [markdown]
# ## 1. Importaciones y funciones auxiliares
# 
# La siguiente celda contiene las importaciones y la función Qn. Se utiliza `statsmodels` cuando está disponible. Qn es un estimador robusto adicional; no garantiza que la escala sea positiva cuando existen muchos valores repetidos.

# %%
"""Código de referencia para los modelos del capítulo 4 del TFM.

Unidad de análisis: una fila por paciente y jornada (df_diario).
Modelos incluidos:
  M1a: referencia estadística poblacional (mediana/MAD, IQR y Qn).
  M1b: Isolation Forest poblacional sin PCA.
  M1c: Isolation Forest poblacional con PCA.
  M2: referencia estadística personalizada (mediana/MAD, IQR, Qn y
      escala intraindividual compartida leave-one-patient-out).
  M3: normalización individual + PCA compartida + Isolation Forest individual.

Requisitos:
    pip install numpy pandas scikit-learn statsmodels openpyxl

Uso desde un notebook:
    from codigo_modelos_tfm import ejecutar_modelos
    resultados = ejecutar_modelos(df_diario, variables_acusticas)

Nota metodológica:
- Las puntuaciones de anomalía no son etiquetas clínicas.
- Isolation Forest se ejecuta con contamination='auto'; sus etiquetas son
  criterios algorítmicos iniciales. Para el análisis principal deben estudiarse
  las puntuaciones continuas y calibrar umbrales con un procedimiento separado.
"""


from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler, StandardScaler
from scipy.stats import spearmanr

try:
    from statsmodels.robust.scale import qn_scale as _statsmodels_qn_scale
except ImportError:  # Se ofrece una alternativa para no detener el programa.
    _statsmodels_qn_scale = None


# -----------------------------------------------------------------------------

# %% [markdown]
# ## 2. Carga y preparación de los datos
# 
# Selecciona **una** de las opciones de carga:
# 
# - `df_diario_csv`: cargar el `df_diario` que ya preparaste en el análisis exploratorio. Es la opción recomendada para conservar exactamente tu procedimiento de agregación.
# - `dataset_original`: cargar `parkinsons_updrs.data` y reconstruir `df_diario` agrupando por `floor(test_time)`, calculando las medias diarias y el número de grabaciones.
# - `variable_existente`: utilizar un `df_diario` que ya esté definido en el kernel actual.
# 
# Si utilizas el CSV, guárdalo junto al cuaderno. Desde tu notebook de preparación puedes generar el archivo con `df_diario.to_csv("df_diario.csv", index=False)`.
# 
# **Comprobación:** el código mostrará el número real de jornadas por paciente. No debe suponerse que todos tienen exactamente 19; se utilizará el recuento del DataFrame cargado.

# %%
# Panel original de 16 biomarcadores (se conserva para referencia y trazabilidad)
variables_originales = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "Shimmer:APQ11", "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "PPE"
]

# Panel común principal para M1, M2 y M3.
# DDP y DDA se excluyen por ser, en la práctica, múltiplos de RAP y APQ3.
VARIABLES_EXCLUIDAS_REDUNDANCIA = ["Jitter:DDP", "Shimmer:DDA"]
variables_acusticas = [
    v for v in variables_originales if v not in VARIABLES_EXCLUIDAS_REDUNDANCIA
]

# Elige: "df_diario_csv", "dataset_original" o "variable_existente"
MODO_CARGA = "df_diario_csv"
RUTA_DF_DIARIO = "../data/df_diario.csv"
RUTA_DATASET_ORIGINAL = "parkinsons_updrs.data"

if MODO_CARGA == "df_diario_csv":
    df_diario = pd.read_csv(RUTA_DF_DIARIO)

elif MODO_CARGA == "dataset_original":
    df_trabajo = pd.read_csv(RUTA_DATASET_ORIGINAL)
    df_trabajo["dia_seguimiento"] = np.floor(
        df_trabajo["test_time"]
    ).astype(int)

    columnas_media = variables_acusticas + [
        "motor_UPDRS", "total_UPDRS", "test_time"
    ]
    agregaciones = {col: "mean" for col in columnas_media}
    agregaciones.update({"age": "first", "sex": "first"})

    df_diario = (
        df_trabajo
        .groupby(["subject#", "dia_seguimiento"], as_index=False)
        .agg(agregaciones)
    )

    conteos = (
        df_trabajo.groupby(["subject#", "dia_seguimiento"])
        .size()
        .rename("n_mediciones")
        .reset_index()
    )
    df_diario = df_diario.merge(
        conteos, on=["subject#", "dia_seguimiento"], how="left"
    )

elif MODO_CARGA == "variable_existente":
    if "df_diario" not in globals():
        raise NameError(
            "No existe df_diario en este kernel. Cárgalo desde CSV o cambia MODO_CARGA."
        )

else:
    raise ValueError("MODO_CARGA no reconocido.")

print("Dimensiones de df_diario:", df_diario.shape)
print("Pacientes:", df_diario["subject#"].nunique())
print("Jornadas por paciente:")
display(df_diario.groupby("subject#")["dia_seguimiento"].nunique().describe())

display(df_diario.head())

# %% [markdown]
# ## 3. Validación y separación cronológica
# 
# Se comprueba que exista una única fila por paciente y jornada, que los biomarcadores sean numéricos y finitos, y que cada paciente tenga al menos una jornada posterior al periodo basal. La separación se realiza de forma individual y cronológica.

# %%
# 1. Validación y separación cronológica
# -----------------------------------------------------------------------------

def preparar_datos(
    df_diario: pd.DataFrame,
    variables_acusticas: Sequence[str],
    n_basal: int = 10,
    id_col: str = "subject#",
    time_col: str = "dia_seguimiento",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Valida df_diario y separa las primeras n_basal jornadas del resto.

    Devuelve (datos_ordenados, basal, evaluacion). Exige una fila única por
    paciente y jornada para evitar duplicar accidentalmente una unidad temporal.
    """
    if not isinstance(df_diario, pd.DataFrame):
        raise TypeError("df_diario debe ser un pandas.DataFrame.")

    requeridas = [id_col, time_col, *variables_acusticas]
    faltantes = [c for c in requeridas if c not in df_diario.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas en df_diario: {faltantes}")
    if n_basal < 3:
        raise ValueError("n_basal debe ser al menos 3 para estimar dispersión.")
    if len(variables_acusticas) == 0:
        raise ValueError("La lista variables_acusticas está vacía.")

    datos = df_diario.copy()
    datos[time_col] = pd.to_numeric(datos[time_col], errors="coerce")
    for col in variables_acusticas:
        datos[col] = pd.to_numeric(datos[col], errors="coerce")

    if datos[[id_col, time_col]].isna().any().any():
        raise ValueError("Hay identificadores o tiempos ausentes/no válidos.")

    duplicados = datos.duplicated([id_col, time_col], keep=False)
    if duplicados.any():
        ejemplo = datos.loc[duplicados, [id_col, time_col]].head(10)
        raise ValueError(
            "Hay más de una fila por paciente y jornada. Agrupa primero a nivel "
            "paciente-día. Ejemplos:\n" + ejemplo.to_string(index=False)
        )

    valores = datos[list(variables_acusticas)].to_numpy(dtype=float)
    if not np.isfinite(valores).all():
        posiciones = np.argwhere(~np.isfinite(valores))[:10]
        raise ValueError(
            "Los biomarcadores contienen NaN o infinitos. Revisa la preparación "
            f"antes de modelar. Primeras posiciones problemáticas: {posiciones.tolist()}"
        )

    datos = datos.sort_values([id_col, time_col]).reset_index(drop=True)
    conteos = datos.groupby(id_col)[time_col].nunique()
    pacientes_insuficientes = conteos[conteos < n_basal + 1]
    if not pacientes_insuficientes.empty:
        raise ValueError(
            f"Estos pacientes no tienen al menos {n_basal + 1} jornadas: "
            f"{pacientes_insuficientes.to_dict()}"
        )

    basales = []
    evaluaciones = []
    for paciente, grupo in datos.groupby(id_col, sort=False):
        grupo = grupo.sort_values(time_col)
        basales.append(grupo.iloc[:n_basal].copy())
        evaluaciones.append(grupo.iloc[n_basal:].copy())

    basal = pd.concat(basales, ignore_index=True)
    evaluacion = pd.concat(evaluaciones, ignore_index=True)

    esperado = datos[id_col].nunique() * n_basal
    if len(basal) != esperado:
        raise RuntimeError("El número de observaciones basales no coincide con pacientes × n_basal.")

    return datos, basal, evaluacion


# -----------------------------------------------------------------------------

# %% [markdown]
# ## 4. Estimadores robustos de dispersión
# 
# Se calculan media, desviación típica, mediana, MAD, IQR y Qn. La jerarquía individual es MAD → IQR → Qn → escala intraindividual compartida *leave-one-patient-out* → no evaluable. Qn puede ser cero cuando existen muchos empates; no se fuerza una escala artificial.

# %%
# 2. Estimadores robustos de dispersión
# -----------------------------------------------------------------------------

def estimar_qn(x: Iterable[float]) -> float:
    """Calcula Qn con statsmodels; si no está instalado, usa la definición directa.

    El valor devuelto usa la constante de consistencia normal 2.21914. La
    implementación alternativa es O(n^2), aceptable para las muestras pequeñas
    de este proyecto. No aplica una corrección adicional de muestra finita.
    """
    arr = np.asarray(list(x), dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return np.nan

    if _statsmodels_qn_scale is not None:
        try:
            valor = float(_statsmodels_qn_scale(arr))
            return valor if np.isfinite(valor) else np.nan
        except Exception:
            pass

    # Definición directa: k-ésima diferencia absoluta ordenada.
    diferencias = np.abs(arr[:, None] - arr[None, :])
    diferencias = diferencias[np.triu_indices(n, k=1)]
    h = n // 2 + 1
    k = h * (h - 1) // 2  # Índice en base 1
    d_k = np.partition(diferencias, k - 1)[k - 1]
    return float(2.219144465985076 * d_k)


def estimar_escala_individual(x: Iterable[float]) -> Dict[str, Union[float, str]]:
    """Jerarquía de escala: MAD -> IQR -> Qn -> no estimable.

    La mediana es el centro individual. Qn no garantiza ser positivo cuando
    MAD e IQR son cero; por eso se mantiene la categoría no estimable.
    """
    arr = np.asarray(list(x), dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mediana": np.nan, "media": np.nan, "std": np.nan,
                "mad": np.nan, "iqr": np.nan, "qn": np.nan,
                "escala": np.nan, "metodo_escala": "sin_datos"}

    med = float(np.median(arr))
    media = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) >= 2 else np.nan
    mad_raw = float(np.median(np.abs(arr - med)))
    q1, q3 = np.quantile(arr, [0.25, 0.75])
    iqr = float(q3 - q1)
    qn = estimar_qn(arr)

    if mad_raw > 0:
        escala, metodo = 1.4826 * mad_raw, "MAD"
    elif iqr > 0:
        escala, metodo = iqr / 1.349, "IQR"
    elif np.isfinite(qn) and qn > 0:
        escala, metodo = qn, "Qn"
    else:
        escala, metodo = np.nan, "no_estimable"

    return {
        "mediana": med,
        "media": media,
        "std": std,
        "mad": mad_raw,
        "iqr": iqr,
        "qn": qn,
        "escala": float(escala) if np.isfinite(escala) else np.nan,
        "metodo_escala": metodo,
    }


# -----------------------------------------------------------------------------

# %% [markdown]
# ## 5. M1a: modelo estadístico poblacional
# 
# Se construye una referencia común para cada biomarcador a partir de todas las observaciones basales de la cohorte. Se calculan puntuaciones clásicas y robustas y se generan indicadores para los umbrales configurados.

# %%
# 3. M1a: modelo estadístico poblacional
# -----------------------------------------------------------------------------

def construir_referencia_poblacional(
    basal: pd.DataFrame,
    variables: Sequence[str],
) -> pd.DataFrame:
    """Calcula centro y dispersión por biomarcador usando las 420 filas basales."""
    filas = []
    for variable in variables:
        est = estimar_escala_individual(basal[variable].to_numpy())
        filas.append({"biomarcador": variable, "n_basal": basal[variable].notna().sum(), **est})
    return pd.DataFrame(filas)


def puntuar_modelo_estadistico(
    evaluacion: pd.DataFrame,
    referencias: pd.DataFrame,
    variables: Sequence[str],
    id_col: str,
    time_col: str,
    umbrales: Sequence[float] = (2.0, 2.5, 3.0, 3.5),
    modo: str = "poblacional",
) -> pd.DataFrame:
    """Calcula puntuaciones Z robustas en formato largo y marcas por umbral."""
    ref = referencias.set_index("biomarcador")
    filas = []
    for _, obs in evaluacion.iterrows():
        for variable in variables:
            r = ref.loc[variable]
            escala = float(r["escala"]) if pd.notna(r["escala"]) else np.nan
            centro = float(r["mediana"]) if pd.notna(r["mediana"]) else np.nan
            valor = float(obs[variable])
            z = (valor - centro) / escala if np.isfinite(escala) and escala > 0 else np.nan
            media = float(r["media"]) if pd.notna(r["media"]) else np.nan
            std = float(r["std"]) if pd.notna(r["std"]) else np.nan
            z_clasico = (valor - media) / std if np.isfinite(std) and std > 0 else np.nan
            fila = {
                id_col: obs[id_col],
                time_col: obs[time_col],
                "modelo": modo,
                "biomarcador": variable,
                "valor": valor,
                "centro_referencia": centro,
                "escala_referencia": escala,
                "metodo_escala": r["metodo_escala"],
                "z_robusto": z,
                "abs_z_robusto": abs(z) if np.isfinite(z) else np.nan,
                "media_referencia": media,
                "std_referencia": std,
                "z_clasico": z_clasico,
                "abs_z_clasico": abs(z_clasico) if np.isfinite(z_clasico) else np.nan,
            }
            if "n_mediciones" in evaluacion.columns:
                fila["n_mediciones"] = obs["n_mediciones"]
            for umbral in umbrales:
                sufijo = str(umbral).replace(".", "_")
                fila[f"anomalia_robusta_{sufijo}"] = bool(abs(z) > umbral) if np.isfinite(z) else pd.NA
                fila[f"anomalia_clasica_{sufijo}"] = bool(abs(z_clasico) > umbral) if np.isfinite(z_clasico) else pd.NA
            filas.append(fila)

    resultado = pd.DataFrame(filas)
    return agregar_persistencia_estadistica(resultado, id_col, time_col)


def agregar_persistencia_estadistica(
    puntuaciones: pd.DataFrame,
    id_col: str,
    time_col: str,
    umbral_persistencia: float = 3.5,
) -> pd.DataFrame:
    """Añade rachas de sesiones registradas con |Z| > umbral_persistencia.

    'sesiones_consecutivas' significa filas sucesivas con medición registrada,
    no días naturales consecutivos.
    """
    if puntuaciones.empty:
        return puntuaciones
    sufijo = str(umbral_persistencia).replace(".", "_")
    flag_col = f"anomalia_robusta_{sufijo}"
    out = puntuaciones.sort_values([id_col, "biomarcador", time_col]).copy()
    out["sesiones_consecutivas"] = 0
    for (_, _), idx in out.groupby([id_col, "biomarcador"]).groups.items():
        racha = 0
        for i in out.loc[idx].sort_values(time_col).index:
            flag = out.at[i, flag_col]
            if pd.notna(flag) and bool(flag):
                racha += 1
            else:
                racha = 0
            out.at[i, "sesiones_consecutivas"] = racha
    out["persistente_2_sesiones"] = out["sesiones_consecutivas"] >= 2
    out["persistente_3_sesiones"] = out["sesiones_consecutivas"] >= 3
    return out


# -----------------------------------------------------------------------------

# %% [markdown]
# ## 6. M2: modelo estadístico personalizado
# 
# Cada paciente obtiene una mediana y una escala propia para cada biomarcador. Si la dispersión individual no es estimable, el código intenta utilizar Qn de los residuos basales de los otros pacientes, centrados por sus respectivas medianas. Esta escala compartida se utiliza solo como último recurso.

# %%
# 4. M2 y M3: referencias individuales y fallback intraindividual compartido
# -----------------------------------------------------------------------------

def construir_referencias_individuales(
    basal: pd.DataFrame,
    variables: Sequence[str],
    id_col: str,
) -> pd.DataFrame:
    """Construye referencias por paciente-variable.

    Jerarquía individual MAD -> IQR -> Qn. Si no se estima escala, utiliza Qn
    sobre residuos basales de los otros pacientes (leave-one-patient-out).
    """
    centros: Dict[Tuple[object, str], float] = {}
    escalas: Dict[Tuple[object, str], Dict[str, Union[float, str]]] = {}
    pacientes = list(basal[id_col].drop_duplicates())

    # Primero: referencias propias de cada paciente.
    for paciente, grupo in basal.groupby(id_col, sort=False):
        for variable in variables:
            est = estimar_escala_individual(grupo[variable].to_numpy())
            centros[(paciente, variable)] = float(est["mediana"])
            escalas[(paciente, variable)] = est

    filas = []
    for paciente in pacientes:
        grupo_p = basal[basal[id_col] == paciente]
        for variable in variables:
            est = dict(escalas[(paciente, variable)])
            escala = float(est["escala"]) if pd.notna(est["escala"]) else np.nan
            metodo = str(est["metodo_escala"])
            escala_compartida = np.nan

            # Segundo: si no hay escala individual, se calcula Qn de los residuos
            # de los demás pacientes, centrados por su propia mediana.
            if not np.isfinite(escala) or escala <= 0:
                residuos_otros = []
                for otro in pacientes:
                    if otro == paciente:
                        continue
                    valores_otros = basal.loc[basal[id_col] == otro, variable].to_numpy(dtype=float)
                    med_otra = centros[(otro, variable)]
                    residuos_otros.extend(valores_otros - med_otra)

                escala_compartida = estimar_qn(residuos_otros)
                if np.isfinite(escala_compartida) and escala_compartida > 0:
                    escala = float(escala_compartida)
                    metodo = "Qn_compartido_LOO"
                else:
                    escala = np.nan
                    metodo = "no_evaluable"

            filas.append({
                id_col: paciente,
                "biomarcador": variable,
                "n_basal": len(grupo_p),
                **est,
                "escala_final": escala,
                "metodo_escala_final": metodo,
                "escala_compartida_LOO": escala_compartida,
            })

    return pd.DataFrame(filas)


def puntuar_modelo_individual(
    evaluacion: pd.DataFrame,
    referencias: pd.DataFrame,
    variables: Sequence[str],
    id_col: str,
    time_col: str,
    umbrales: Sequence[float] = (2.0, 2.5, 3.0, 3.5),
) -> pd.DataFrame:
    """Calcula puntuaciones robustas individuales para M2."""
    refs = referencias.set_index([id_col, "biomarcador"])
    filas = []
    for _, obs in evaluacion.iterrows():
        paciente = obs[id_col]
        for variable in variables:
            r = refs.loc[(paciente, variable)]
            centro = float(r["mediana"])
            escala = float(r["escala_final"]) if pd.notna(r["escala_final"]) else np.nan
            valor = float(obs[variable])
            z = (valor - centro) / escala if np.isfinite(escala) and escala > 0 else np.nan
            media = float(r["media"]) if pd.notna(r["media"]) else np.nan
            std = float(r["std"]) if pd.notna(r["std"]) else np.nan
            z_clasico = (valor - media) / std if np.isfinite(std) and std > 0 else np.nan
            fila = {
                id_col: paciente,
                time_col: obs[time_col],
                "modelo": "M2_individual_estadistico",
                "biomarcador": variable,
                "valor": valor,
                "centro_referencia": centro,
                "escala_referencia": escala,
                "metodo_escala": r["metodo_escala_final"],
                "z_robusto": z,
                "abs_z_robusto": abs(z) if np.isfinite(z) else np.nan,
                "media_referencia": media,
                "std_referencia": std,
                "z_clasico": z_clasico,
                "abs_z_clasico": abs(z_clasico) if np.isfinite(z_clasico) else np.nan,
            }
            if "n_mediciones" in evaluacion.columns:
                fila["n_mediciones"] = obs["n_mediciones"]
            for umbral in umbrales:
                sufijo = str(umbral).replace(".", "_")
                fila[f"anomalia_robusta_{sufijo}"] = bool(abs(z) > umbral) if np.isfinite(z) else pd.NA
                fila[f"anomalia_clasica_{sufijo}"] = bool(abs(z_clasico) > umbral) if np.isfinite(z_clasico) else pd.NA
            filas.append(fila)
    return agregar_persistencia_estadistica(pd.DataFrame(filas), id_col, time_col)


def normalizar_individualmente(
    datos: pd.DataFrame,
    referencias: pd.DataFrame,
    variables: Sequence[str],
    id_col: str,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Transforma variables a desviaciones robustas usando parámetros individuales.

    Para mantener una matriz completa común, conserva solo las variables con
    escala válida para todos los pacientes. Devuelve (matriz, variables_validas,
    variables_excluidas).
    """
    refs = referencias.set_index([id_col, "biomarcador"])
    pacientes = list(datos[id_col].drop_duplicates())
    validas = []
    excluidas = []
    for variable in variables:
        ok = True
        for paciente in pacientes:
            escala = refs.loc[(paciente, variable), "escala_final"]
            if pd.isna(escala) or float(escala) <= 0:
                ok = False
                break
        (validas if ok else excluidas).append(variable)

    if not validas:
        raise ValueError(
            "Ningún biomarcador tiene una escala válida para todos los pacientes; "
            "no se puede construir la matriz PCA común."
        )

    salida = datos[[id_col]].copy()
    for variable in validas:
        z = []
        for _, fila in datos.iterrows():
            r = refs.loc[(fila[id_col], variable)]
            z.append((float(fila[variable]) - float(r["mediana"])) / float(r["escala_final"]))
        salida[variable] = z
    return salida, validas, excluidas


# -----------------------------------------------------------------------------

# %% [markdown]
# ## 7. Funciones comunes de Isolation Forest
# 
# Estas funciones crean los detectores, generan las puntuaciones continuas y añaden indicadores algorítmicos. `anomaly_score` invierte el signo de `score_samples`, de forma que valores mayores indiquen mayor anomalía. `predict()` usa el umbral interno de `contamination='auto'`; no debe interpretarse como una etiqueta clínica.

# %%
# 5. Funciones comunes para Isolation Forest
# -----------------------------------------------------------------------------

def crear_if(
    n_estimators: int = 200,
    random_state: int = 42,
) -> IsolationForest:
    """Crea un Isolation Forest sin fijar una prevalencia de anomalías."""
    return IsolationForest(
        n_estimators=n_estimators,
        max_samples="auto",
        contamination="auto",
        max_features=1.0,
        random_state=random_state,
        n_jobs=1,
    )


def puntuar_if(
    modelo: IsolationForest,
    X: np.ndarray,
    ids: pd.DataFrame,
    id_col: str,
    time_col: str,
    nombre_modelo: str,
    configuracion: Optional[dict] = None,
) -> pd.DataFrame:
    """Devuelve anomalía=-score_samples (mayor implica más anómalo)."""
    scores_norm = modelo.score_samples(X)
    pred = modelo.predict(X)  # 1=inlier, -1=outlier según offset_ del modelo
    resultado = ids[[id_col, time_col]].copy().reset_index(drop=True)
    resultado["modelo"] = nombre_modelo
    resultado["score_samples_sklearn"] = scores_norm
    resultado["anomaly_score"] = -scores_norm
    resultado["decision_function"] = modelo.decision_function(X)
    resultado["prediccion_if_auto"] = pred
    resultado["anomalia_if_auto"] = pred == -1
    if configuracion:
        for clave, valor in configuracion.items():
            resultado[clave] = valor
    if "n_mediciones" in ids.columns:
        resultado["n_mediciones"] = ids["n_mediciones"].to_numpy()
    return agregar_persistencia_if(resultado, id_col, time_col)


def agregar_persistencia_if(
    puntuaciones: pd.DataFrame,
    id_col: str,
    time_col: str,
) -> pd.DataFrame:
    """Cuenta sesiones registradas consecutivas marcadas por predict()."""
    if puntuaciones.empty:
        return puntuaciones
    out = puntuaciones.sort_values([id_col, time_col]).copy()
    out["sesiones_consecutivas_anomalias"] = 0
    for paciente, idx in out.groupby(id_col).groups.items():
        racha = 0
        for i in out.loc[idx].sort_values(time_col).index:
            if bool(out.at[i, "anomalia_if_auto"]):
                racha += 1
            else:
                racha = 0
            out.at[i, "sesiones_consecutivas_anomalias"] = racha
    out["persistente_2_sesiones"] = out["sesiones_consecutivas_anomalias"] >= 2
    out["persistente_3_sesiones"] = out["sesiones_consecutivas_anomalias"] >= 3
    return out


def ejecutar_if_poblacional_sin_pca(
    basal: pd.DataFrame,
    evaluacion: pd.DataFrame,
    variables: Sequence[str],
    id_col: str,
    time_col: str,
    n_estimators: int = 200,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, IsolationForest]:
    """M1b: un Isolation Forest global en las variables originales.

    No se aplica escalado: Isolation Forest utiliza particiones aleatorias entre
    mínimos y máximos por característica y es invariante a transformaciones
    afines positivas de cada variable, salvo efectos numéricos.
    """
    modelo = crear_if(n_estimators, random_state)
    X_train = basal[list(variables)].to_numpy(dtype=float)
    X_test = evaluacion[list(variables)].to_numpy(dtype=float)
    modelo.fit(X_train)
    ids = evaluacion[[id_col, time_col] + (["n_mediciones"] if "n_mediciones" in evaluacion.columns else [])]
    scores = puntuar_if(
        modelo, X_test, ids, id_col, time_col,
        "M1_IF_poblacional_sin_PCA",
        {"n_componentes": np.nan, "n_variables_entrada": len(variables)},
    )
    return scores, modelo


def ejecutar_if_poblacional_con_pca(
    basal: pd.DataFrame,
    evaluacion: pd.DataFrame,
    variables: Sequence[str],
    id_col: str,
    time_col: str,
    n_componentes: Sequence[int] = (2, 3, 4),
    n_estimators: int = 200,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """M1c: escalado robusto poblacional + PCA + un IF global por configuración."""
    Xb = basal[list(variables)].to_numpy(dtype=float)
    Xe = evaluacion[list(variables)].to_numpy(dtype=float)

    # El escalador se ajusta únicamente con el periodo basal.
    scaler = RobustScaler(quantile_range=(25.0, 75.0))
    Xb_s = scaler.fit_transform(Xb)
    Xe_s = scaler.transform(Xe)

    # Elimina características constantes en el conjunto basal escalado.
    varianzas = np.var(Xb_s, axis=0)
    mascara = varianzas > 1e-12
    vars_usadas = [v for v, keep in zip(variables, mascara) if keep]
    if len(vars_usadas) < 2:
        raise ValueError("Menos de dos biomarcadores presentan variabilidad basal para PCA.")
    Xb_s = Xb_s[:, mascara]
    Xe_s = Xe_s[:, mascara]

    scores_total = []
    varianza_total = []
    modelos = {"scaler": scaler, "modelos": {}, "variables_pca": vars_usadas}

    for n_comp in n_componentes:
        if n_comp > min(Xb_s.shape[0], Xb_s.shape[1]):
            warnings.warn(f"Se omite PCA con {n_comp} componentes: dimensión no válida.")
            continue
        pca = PCA(n_components=n_comp, svd_solver="full")
        Tb = pca.fit_transform(Xb_s)
        Te = pca.transform(Xe_s)

        modelo = crear_if(n_estimators, random_state)
        modelo.fit(Tb)
        ids = evaluacion[[id_col, time_col] + (["n_mediciones"] if "n_mediciones" in evaluacion.columns else [])]
        scores = puntuar_if(
            modelo, Te, ids, id_col, time_col,
            f"M1_IF_PCA_{n_comp}componentes",
            {"n_componentes": n_comp, "n_variables_entrada": len(vars_usadas)},
        )
        scores_total.append(scores)
        modelos["modelos"][n_comp] = {"pca": pca, "if": modelo}
        varianza_total.append({
            "modelo": "M1_PCA_poblacional",
            "n_componentes": n_comp,
            "varianza_explicada_total": float(np.sum(pca.explained_variance_ratio_)),
            "varianza_por_componente": list(pca.explained_variance_ratio_),
            "variables_utilizadas": ", ".join(vars_usadas),
        })

    scores_df = pd.concat(scores_total, ignore_index=True) if scores_total else pd.DataFrame()
    varianza_df = pd.DataFrame(varianza_total)
    return scores_df, varianza_df, modelos


# -----------------------------------------------------------------------------

# %% [markdown]
# ## 8. M3: PCA compartida + Isolation Forest individual
# 
# M3 utiliza una representación compartida aprendida con los datos basales de la cohorte y un Isolation Forest independiente para cada paciente. Se excluyen del panel común dos variables prácticamente derivadas (`Jitter:DDP` y `Shimmer:DDA`), se normalizan los biomarcadores respecto a la referencia individual y se aplica un escalado común antes de PCA. La calibración comparable de M1, M2 y M3 se realiza posteriormente mediante diez particiones internas *leave-one-baseline-session-out*; no se utilizará el umbral automático de `predict()` como resultado principal.

# %%
# 6. M3 corregido: PCA compartida + Isolation Forest individual
# -----------------------------------------------------------------------------
# Características principales:
# 1) Se utiliza el panel común de 14 biomarcadores, excluyendo Jitter:DDP y
#    Shimmer:DDA por redundancia algebraica práctica.
# 2) Se normalizan individualmente los biomarcadores y se aplica StandardScaler
#    antes de la PCA compartida. Los escaladores y la PCA se ajustan solo con datos basales.
# 3) Se entrena un Isolation Forest independiente por paciente y configuración.
# 4) La calibración comparable OOF de M1, M2 y M3 se realiza una sola vez en la
#    sección 13 mediante diez particiones leave-one-baseline-session-out.
# 5) Se estudia la estabilidad de puntuaciones entre semillas y la sensibilidad
#    al tamaño basal, manteniendo una ventana de evaluación común.
# -----------------------------------------------------------------------------

M3_VARIABLES_EXCLUIDAS_REDUNDANCIA = ["Jitter:DDP", "Shimmer:DDA"]


def _m3_separar_con_ventana_comun(
    datos: pd.DataFrame,
    n_basal: int,
    eval_despues_de: int = 10,
    id_col: str = "subject#",
    time_col: str = "dia_seguimiento",
):
    """Separa n_basal jornadas iniciales y evalúa siempre después de la jornada N.

    Para sensibilidad n_basal=5 u 8, las jornadas intermedias hasta la 10 no se
    usan ni para entrenar ni para evaluar. Así todas las configuraciones se
    comparan sobre exactamente la misma ventana temporal.
    """
    basales, evaluaciones, diagnosticos = [], [], []
    ordenados = datos.sort_values([id_col, time_col]).reset_index(drop=True)
    for paciente, grupo in ordenados.groupby(id_col, sort=False):
        grupo = grupo.sort_values(time_col).reset_index(drop=True)
        if len(grupo) <= eval_despues_de:
            raise ValueError(
                "El paciente {} no tiene observaciones posteriores a la jornada {}.".format(
                    paciente, eval_despues_de
                )
            )
        if len(grupo) < n_basal:
            raise ValueError("El paciente {} no alcanza el tamaño basal solicitado.".format(paciente))
        basales.append(grupo.iloc[:n_basal].copy())
        evaluaciones.append(grupo.iloc[eval_despues_de:].copy())
        diagnosticos.append({
            id_col: paciente,
            "jornadas_totales": int(len(grupo)),
            "jornadas_basales": int(n_basal),
            "jornadas_omitidas_antes_evaluacion": int(max(0, eval_despues_de - n_basal)),
            "jornadas_evaluacion_comun": int(len(grupo.iloc[eval_despues_de:])),
        })
    return (
        pd.concat(basales, ignore_index=True),
        pd.concat(evaluaciones, ignore_index=True),
        pd.DataFrame(diagnosticos),
    )


def _m3_ajustar_representacion_compartida(
    basal: pd.DataFrame,
    datos_transformar: pd.DataFrame,
    referencias: pd.DataFrame,
    variables: Sequence[str],
    n_componentes: int,
    id_col: str = "subject#",
):
    """Normalización individual + StandardScaler compartido + PCA compartida."""
    basal_norm, validas_b, excluidas_b = normalizar_individualmente(
        basal, referencias, variables, id_col
    )
    datos_norm, validas_d, excluidas_d = normalizar_individualmente(
        datos_transformar, referencias, variables, id_col
    )
    variables_validas = [v for v in variables if v in validas_b and v in validas_d]
    if len(variables_validas) < n_componentes:
        raise ValueError(
            "No hay suficientes biomarcadores válidos para PCA-{}: {} válidos.".format(
                n_componentes, len(variables_validas)
            )
        )

    Xb = basal_norm[variables_validas].to_numpy(dtype=float)
    Xd = datos_norm[variables_validas].to_numpy(dtype=float)

    # Segundo escalado: PCA se ajusta sobre correlaciones de las desviaciones individuales.
    scaler = StandardScaler()
    Xb_scaled = scaler.fit_transform(Xb)
    Xd_scaled = scaler.transform(Xd)

    pca = PCA(n_components=n_componentes, svd_solver="full")
    Tb = pca.fit_transform(Xb_scaled)
    Td = pca.transform(Xd_scaled)

    excluidas = sorted(set(list(excluidas_b) + list(excluidas_d)))
    return scaler, pca, Tb, Td, variables_validas, excluidas


def _m3_ajustar_y_puntuar_individual(
    basal: pd.DataFrame,
    evaluacion: pd.DataFrame,
    referencias: pd.DataFrame,
    variables: Sequence[str],
    n_componentes: int,
    semillas: Sequence[int],
    n_estimators: int = 100,
    id_col: str = "subject#",
    time_col: str = "dia_seguimiento",
):
    """Ajusta PCA compartida y un Isolation Forest por paciente y semilla."""
    scaler, pca, Tb, Te, validas, excluidas = _m3_ajustar_representacion_compartida(
        basal, evaluacion, referencias, variables, n_componentes, id_col
    )
    basal_ids = basal[id_col].to_numpy()
    eval_ids = evaluacion[id_col].to_numpy()
    filas_scores = []
    modelos_por_semilla = {}

    for semilla in semillas:
        modelos_paciente = {}
        for paciente in pd.unique(basal_ids):
            mask_b = basal_ids == paciente
            mask_e = eval_ids == paciente
            modelo = crear_if(n_estimators=n_estimators, random_state=int(semilla))
            modelo.fit(Tb[mask_b])
            modelos_paciente[paciente] = modelo
            puntuacion = -modelo.score_samples(Te[mask_e])
            columnas_id = [id_col, time_col]
            if "n_mediciones" in evaluacion.columns:
                columnas_id.append("n_mediciones")
            fila = evaluacion.loc[mask_e, columnas_id].copy().reset_index(drop=True)
            fila["modelo"] = "M3_PCA_IF_individual"
            fila["anomaly_score"] = puntuacion
            fila["n_componentes"] = int(n_componentes)
            fila["seed"] = int(semilla)
            fila["n_basal"] = int(mask_b.sum())
            fila["n_variables_entrada"] = int(len(validas))
            filas_scores.append(fila)
        modelos_por_semilla[int(semilla)] = modelos_paciente

    scores = pd.concat(filas_scores, ignore_index=True) if filas_scores else pd.DataFrame()
    modelos = {
        "scaler": scaler,
        "pca": pca,
        "modelos_pacientes": modelos_por_semilla.get(int(semillas[0]), {}),
        "modelos_por_semilla": modelos_por_semilla,
        "variables_utilizadas": list(validas),
        "variables_excluidas": list(excluidas),
        "n_componentes": int(n_componentes),
    }
    cargas = pd.DataFrame(
        pca.components_.T,
        index=validas,
        columns=["PC{}".format(i + 1) for i in range(n_componentes)],
    ).reset_index().rename(columns={"index": "biomarcador"})
    return scores, modelos, cargas


def ejecutar_m3_corregido(
    datos: pd.DataFrame,
    basal: pd.DataFrame,
    evaluacion: pd.DataFrame,
    referencias_m2: pd.DataFrame,
    variables_originales: Sequence[str],
    n_basal: int = 10,
    n_componentes: Sequence[int] = (2, 3, 4),
    n_estimators: int = 100,
    semillas: Sequence[int] = (42, 101, 202),
    id_col: str = "subject#",
    time_col: str = "dia_seguimiento",
):
    """Ejecuta M3: representación compartida, detectores individuales y sensibilidad basal.

    La calibración OOF comparable se ejecuta después, para M1, M2 y M3 juntos.
    """
    # El panel común de 14 variables ya se define antes de ejecutar los modelos.
    # Se registran las dos variables redundantes presentes en el dataset original
    # pero excluidas del panel común.
    variables_excluidas_redundancia = [
        v for v in M3_VARIABLES_EXCLUIDAS_REDUNDANCIA
        if v in datos.columns and v not in variables_originales
    ]
    variables_m3 = list(variables_originales)

    # Diagnóstico de redundancia algebraica sobre la cohorte completa.
    # Es un diagnóstico descriptivo; no se utiliza para ajustar el modelo.
    redundancia = []
    relaciones = [
        ("Jitter:DDP", "Jitter:RAP", 3.0, "Jitter:DDP ≈ 3 × Jitter:RAP"),
        ("Shimmer:DDA", "Shimmer:APQ3", 3.0, "Shimmer:DDA ≈ 3 × Shimmer:APQ3"),
    ]
    for derivada, base, factor, etiqueta in relaciones:
        if derivada in datos.columns and base in datos.columns:
            ratio = datos[derivada] / (factor * datos[base]).replace(0, np.nan)
            error = (datos[derivada] - factor * datos[base]).abs()
            redundancia.append({
                "relacion": etiqueta,
                "media_ratio": float(ratio.mean()),
                "sd_ratio": float(ratio.std()),
                "min_ratio": float(ratio.min()),
                "max_ratio": float(ratio.max()),
                "error_abs_max": float(error.max()),
            })
    redundancia_df = pd.DataFrame(redundancia)

    # Correlaciones entre las 16 variables en las desviaciones individuales basales.
    refs_full = referencias_m2
    z_full, vars_corr, excl_corr = normalizar_individualmente(
        basal, refs_full, variables_originales, id_col
    )
    correlaciones = z_full[vars_corr].corr()
    pares = []
    for i, v1 in enumerate(vars_corr):
        for v2 in vars_corr[i + 1:]:
            corr = float(correlaciones.loc[v1, v2])
            pares.append({"variable_1": v1, "variable_2": v2,
                          "correlacion": corr, "abs_correlacion": abs(corr)})
    pares_df = pd.DataFrame(pares)
    if not pares_df.empty:
        pares_df = pares_df.sort_values("abs_correlacion", ascending=False)

    # Comparación diagnóstica PCA con 16 vs 14 variables y con/sin segundo escalado.
    pca_comparacion = []
    diagnosticos_variables = [("panel_comun_14", vars_corr)]
    for nombre, feats in diagnosticos_variables:
        if len(feats) < 2:
            continue
        X = z_full[feats].to_numpy(dtype=float)
        for tipo_escalado in ["sin_escalado_global", "StandardScaler"]:
            Xp = X if tipo_escalado == "sin_escalado_global" else StandardScaler().fit_transform(X)
            pca_diag = PCA(n_components=min(8, Xp.shape[1]), svd_solver="full").fit(Xp)
            acumulada = 0.0
            for j, ratio in enumerate(pca_diag.explained_variance_ratio_, start=1):
                acumulada += float(ratio)
                pca_comparacion.append({
                    "variables": nombre,
                    "escalado": tipo_escalado,
                    "componente": j,
                    "varianza": float(ratio),
                    "varianza_acumulada": acumulada,
                })
    pca_comparacion_df = pd.DataFrame(pca_comparacion)

    # Referencia final de M3 basada en el mismo periodo basal que M2.
    refs_m3 = referencias_m2[
        referencias_m2["biomarcador"].isin(variables_m3)
    ].copy()

    # La calibración común OOF se ejecuta en una sección posterior para M1, M2 y M3.
    # Evitamos duplicar aquí la antigua calibración 8/2, que mezclaba un diseño
    # distinto con la calibración comparable de diez particiones.
    calibraciones_df = pd.DataFrame(columns=[
        id_col, time_col, "n_componentes", "seed", "score_calibracion"
    ])
    umbrales_df = pd.DataFrame(columns=[
        "n_componentes", "seed", "cuantil", "umbral", "n_scores_calibracion"
    ])
    folds_df = pd.DataFrame(columns=[
        "n_train_cohorte", "n_cal_cohorte", "n_train_por_paciente",
        "n_cal_por_paciente", "posiciones_calibracion", "n_componentes"
    ])

    # Ajuste final: comp. 2 y 4 con semilla 42; comp. 3 con 3 semillas.
    scores_all, varianza_rows, cargas_all = [], [], []
    modelos_m3 = {
        "variables_originales": list(variables_originales),
        "variables_utilizadas": list(variables_m3),
        "variables_excluidas": list(variables_excluidas_redundancia),
        "n_estimators": int(n_estimators),
        "semillas": [int(s) for s in semillas],
        "por_componentes": {},
    }
    refs_m3_salida = None

    for n_comp in n_componentes:
        semillas_cfg = list(semillas) if int(n_comp) == 3 else [int(semillas[0])]
        scores_comp, modelos_comp, cargas = _m3_ajustar_y_puntuar_individual(
            basal, evaluacion, refs_m3, variables_m3, int(n_comp), semillas_cfg,
            n_estimators=n_estimators, id_col=id_col, time_col=time_col
        )
        # Las puntuaciones se calibrarán después mediante validación OOF común.
        # En esta fase solo conservamos las puntuaciones continuas del detector.
        scores_all.append(scores_comp)

        pca = modelos_comp["pca"]
        for j, ratio in enumerate(pca.explained_variance_ratio_, start=1):
            varianza_rows.append({
                "n_componentes_ajustados": int(n_comp),
                "componente": int(j),
                "varianza_explicada": float(ratio),
                "varianza_acumulada": float(np.sum(pca.explained_variance_ratio_[:j])),
            })
        cargas["n_componentes_ajustados"] = int(n_comp)
        cargas_all.append(cargas)
        modelos_m3["por_componentes"][int(n_comp)] = modelos_comp
        if refs_m3_salida is None:
            refs_m3_salida = refs_m3.copy()

    scores_df = pd.concat(scores_all, ignore_index=True)
    varianza_df = pd.DataFrame(varianza_rows)
    cargas_df = pd.concat(cargas_all, ignore_index=True)

    # Estabilidad entre semillas: se evalúan las puntuaciones continuas.
    # Las alertas binarias se calcularán en la sección posterior con calibración OOF.
    estabilidad_rows = []
    for n_comp, grupo in scores_df.groupby("n_componentes"):
        available = sorted(grupo["seed"].unique())
        if len(available) < 2:
            estabilidad_rows.append({
                "analisis": "semillas", "n_componentes": int(n_comp),
                "seed": int(available[0]), "spearman_media": np.nan,
                "jaccard_media": np.nan,
                "nota": "Solo una semilla: se informa la distribución de puntuaciones."
            })
            continue
        wide = grupo.pivot_table(
            index=[id_col, time_col], columns="seed", values="anomaly_score"
        )
        cors = []
        for ix, s1 in enumerate(available):
            for s2 in available[ix + 1:]:
                corr_value = spearmanr(wide[s1], wide[s2])[0]
                cors.append(float(corr_value) if np.isfinite(corr_value) else np.nan)
        estabilidad_rows.append({
            "analisis": "resumen_semillas", "n_componentes": int(n_comp),
            "seed": "pares",
            "spearman_media": float(np.nanmean(cors)) if len(cors) else np.nan,
            "spearman_min": float(np.nanmin(cors)) if len(cors) else np.nan,
            "jaccard_media": np.nan,
            "jaccard_min": np.nan,
            "nota": "Jaccard no calculado aquí: requiere calibrar cada semilla por separado."
        })
        for seed, gg in grupo.groupby("seed"):
            estabilidad_rows.append({
                "analisis": "semilla_individual", "n_componentes": int(n_comp),
                "seed": int(seed),
                "score_mediana": float(gg["anomaly_score"].median()),
                "score_q95": float(gg["anomaly_score"].quantile(0.95)),
                "n_observaciones": int(len(gg)),
            })
    estabilidad_df = pd.DataFrame(estabilidad_rows)

    # Sensibilidad al periodo basal con ventana común: evaluar siempre tras jornada 10.
    sensibilidad_scores = []
    sensibilidad_varianza = []
    for n_base_sens in [5, 8, 10]:
        basal_s, eval_s, diag_s = _m3_separar_con_ventana_comun(
            datos, n_base_sens, eval_despues_de=10, id_col=id_col, time_col=time_col
        )
        if n_base_sens == 10:
            scores_s = scores_df[(scores_df["n_componentes"] == 3) & (scores_df["seed"] == int(semillas[0]))].copy()
            pca_var_s = varianza_df.copy()
            pca_var_s["n_basal"] = 10
        else:
            refs_s = construir_referencias_individuales(basal_s, variables_m3, id_col)
            sc_s, mod_s, _ = _m3_ajustar_y_puntuar_individual(
                basal_s, eval_s, refs_s, variables_m3, 3, [int(semillas[0])],
                n_estimators=n_estimators, id_col=id_col, time_col=time_col
            )
            sc_s["n_basal_sensibilidad"] = int(n_base_sens)
            scores_s = sc_s
            pca_var_s = pd.DataFrame([
                {"n_basal": int(n_base_sens), "componente": int(j),
                 "varianza_explicada": float(v),
                 "varianza_acumulada": float(np.sum(mod_s["pca"].explained_variance_ratio_[:j]))}
                for j, v in enumerate(mod_s["pca"].explained_variance_ratio_, start=1)
            ])
        scores_s["n_basal_sensibilidad"] = int(n_base_sens)
        sensibilidad_scores.append(scores_s)
        if n_base_sens == 10:
            pca_var_s = pd.DataFrame([
                {"n_basal": 10, "componente": int(r["componente"]),
                 "varianza_explicada": float(r["varianza_explicada"]),
                 "varianza_acumulada": float(r["varianza_acumulada"])}
                for _, r in pca_var_s.iterrows()
            ])
        sensibilidad_varianza.append(pca_var_s)

    sens_scores_df = pd.concat(sensibilidad_scores, ignore_index=True)
    sens_var_df = pd.concat(sensibilidad_varianza, ignore_index=True)
    sens_summary_rows = []
    base10 = sens_scores_df[sens_scores_df["n_basal_sensibilidad"] == 10].sort_values([id_col, time_col])["anomaly_score"].to_numpy()
    for n_base_sens, grupo in sens_scores_df.groupby("n_basal_sensibilidad"):
        var_row = sens_var_df.loc[
            (sens_var_df["n_basal"] == int(n_base_sens)) &
            (sens_var_df["componente"] == 3),
            "varianza_acumulada"
        ]
        sens_summary_rows.append({
            "n_basal": int(n_base_sens), "n_observaciones_eval": int(len(grupo)),
            "score_mediana": float(grupo["anomaly_score"].median()),
            "score_q95": float(grupo["anomaly_score"].quantile(0.95)),
            "score_q99": float(grupo["anomaly_score"].quantile(0.99)),
            "varianza_pca_3_componentes": float(var_row.iloc[0]) if len(var_row) else np.nan,
        })
    sens_summary_df = pd.DataFrame(sens_summary_rows)
    sens_rank_rows = []
    for n_base_sens in [5, 8]:
        curr = sens_scores_df[sens_scores_df["n_basal_sensibilidad"] == n_base_sens].sort_values([id_col, time_col])["anomaly_score"].to_numpy()
        corr_value = spearmanr(curr, base10)[0]
        sens_rank_rows.append({
            "comparacion": "n={} frente a n=10".format(n_base_sens),
            "spearman": float(corr_value) if np.isfinite(corr_value) else np.nan,
        })
    sens_rank_df = pd.DataFrame(sens_rank_rows)

    # Resumen descriptivo por paciente, sin umbrales binarios antiguos.
    principal = scores_df[
        (scores_df["n_componentes"] == 3) &
        (scores_df["seed"] == int(semillas[0]))
    ].copy()
    detecciones_paciente = principal.groupby(id_col, as_index=False).agg(
        n_eval=("anomaly_score", "size"),
        score_mediano=("anomaly_score", "median"),
        score_q95=("anomaly_score", lambda x: x.quantile(0.95)),
        score_maximo=("anomaly_score", "max"),
    )

    # Intervalos temporales observados: las jornadas no son necesariamente consecutivas.
    intervalos = []
    for paciente, grupo in datos.groupby(id_col):
        tiempos = np.sort(grupo[time_col].to_numpy(dtype=float))
        diferencias = np.diff(tiempos)
        intervalos.append({
            id_col: paciente,
            "n_jornadas": int(len(tiempos)),
            "mediana_intervalo": float(np.median(diferencias)) if len(diferencias) else np.nan,
            "media_intervalo": float(np.mean(diferencias)) if len(diferencias) else np.nan,
            "max_intervalo": float(np.max(diferencias)) if len(diferencias) else np.nan,
        })
    intervalos_df = pd.DataFrame(intervalos)

    diagnostico_df = pd.DataFrame([{
        "n_pacientes": int(datos[id_col].nunique()),
        "n_observaciones": int(len(datos)),
        "min_jornadas": int(datos.groupby(id_col)[time_col].nunique().min()),
        "media_jornadas": float(datos.groupby(id_col)[time_col].nunique().mean()),
        "mediana_jornadas": float(datos.groupby(id_col)[time_col].nunique().median()),
        "max_jornadas": int(datos.groupby(id_col)[time_col].nunique().max()),
        "n_basal_principal": int(n_basal),
        "n_obs_basal": int(len(basal)),
        "n_obs_eval_comun": int(len(evaluacion)),
        "n_variables_originales": int(len(variables_originales)),
        "n_variables_m3": int(len(variables_m3)),
        "variables_excluidas": ", ".join(variables_excluidas_redundancia),
        "n_estimators_m3": int(n_estimators),
        "semillas": ", ".join([str(s) for s in semillas]),
    }])

    return {
        "scores": scores_df,
        "referencias": refs_m3_salida,
        "varianza": varianza_df,
        "cargas": cargas_df,
        "modelos": modelos_m3,
        "calibracion": calibraciones_df,
        "umbrales": umbrales_df,
        "folds": folds_df,
        "estabilidad": estabilidad_df,
        "sensibilidad_scores": sens_scores_df,
        "sensibilidad_varianza": sens_var_df,
        "sensibilidad_resumen": sens_summary_df,
        "sensibilidad_rangos": sens_rank_df,
        "detecciones_paciente": detecciones_paciente,
        "redundancia": redundancia_df,
        "correlaciones": correlaciones.reset_index().rename(columns={"index": "biomarcador"}),
        "pares_correlacion": pares_df,
        "pca_comparacion": pca_comparacion_df,
        "intervalos": intervalos_df,
        "diagnostico": diagnostico_df,
        "diagnostico_separacion": pd.concat([
            _m3_separar_con_ventana_comun(datos, n, eval_despues_de=10, id_col=id_col, time_col=time_col)[2]
            for n in [5, 8, 10]
        ], ignore_index=True),
    }


# %% [markdown]
# ## 9. Resúmenes y exportación
# 
# Se preparan tablas resumen y se exportan los resultados a Excel. Los objetos entrenados se conservan en el diccionario `resultados`, pero no se serializan dentro del Excel.

# %%
# 7. Resúmenes y exportación
# -----------------------------------------------------------------------------

def resumir_detecciones_estadisticas(
    puntuaciones: pd.DataFrame,
    id_col: str,
    umbral: float = 3.5,
) -> pd.DataFrame:
    """Resume por paciente-jornada cuántos biomarcadores superan el umbral."""
    if puntuaciones.empty:
        return pd.DataFrame()
    sufijo = str(umbral).replace(".", "_")
    flag = f"anomalia_robusta_{sufijo}"
    temp = puntuaciones.copy()
    temp["flag_num"] = temp[flag].astype("boolean").fillna(False).astype(int)
    claves = [id_col, "dia_seguimiento"]
    resumen = temp.groupby(claves, as_index=False).agg(
        n_biomarcadores_evaluables=("z_robusto", "count"),
        n_biomarcadores_anomalos=("flag_num", "sum"),
        mediana_abs_z=("abs_z_robusto", "median"),
        max_abs_z=("abs_z_robusto", "max"),
    )
    resumen["proporcion_biomarcadores_anomalos"] = (
        resumen["n_biomarcadores_anomalos"] /
        resumen["n_biomarcadores_evaluables"].replace(0, np.nan)
    )
    return resumen


def exportar_resultados_excel(resultados: dict, ruta: str = "Resultados_modelos_TFM_calibrados.xlsx") -> str:
    """Exporta tablas principales a Excel; no exporta objetos de modelos."""
    hojas = {
        "Separacion_datos": resultados.get("diagnostico_datos"),
        "M1_Estadistico_ref": resultados.get("m1_ref"),
        "M1_Estadistico_scores": resultados.get("m1_scores"),
        "M1_IF_sin_PCA": resultados.get("m1_if_raw_scores"),
        "M1_IF_con_PCA": resultados.get("m1_if_pca_scores"),
        "M1_PCA_varianza": resultados.get("m1_pca_varianza"),
        "M2_Ref_individual": resultados.get("m2_refs"),
        "M2_Scores": resultados.get("m2_scores"),
        "M2_Resumen_diario": resultados.get("m2_resumen_diario"),
        "M3_Ref_individual": resultados.get("m3_refs"),
        "M3_IF_individual": resultados.get("m3_scores"),
        "M3_PCA_varianza": resultados.get("m3_pca_varianza"),
        "M3_PCA_cargas": resultados.get("m3_pca_cargas"),
        "M3_Calibracion": resultados.get("m3_calibracion"),
        "M3_Umbrales": resultados.get("m3_umbrales"),
        "M3_Folds": resultados.get("m3_folds"),
        "M3_Estabilidad": resultados.get("m3_estabilidad"),
        "M3_Sens_scores": resultados.get("m3_sensibilidad_scores"),
        "M3_Sens_resumen": resultados.get("m3_sensibilidad_resumen"),
        "M3_Sens_rangos": resultados.get("m3_sensibilidad_rangos"),
        "M3_Det_paciente": resultados.get("m3_detecciones_paciente"),
        "M3_Redundancia": resultados.get("m3_redundancia"),
        "M3_Correlaciones": resultados.get("m3_correlaciones"),
        "M3_Pares_corr": resultados.get("m3_pares_correlacion"),
        "M3_PCA_comparacion": resultados.get("m3_pca_comparacion"),
        "M3_Intervalos": resultados.get("m3_intervalos"),
        "M3_Diagnostico": resultados.get("m3_diagnostico"),
        "M3_Diagnostico_split": resultados.get("m3_diagnostico_separacion"),
        "Escalas_no_estimables": resultados.get("diagnostico_escalas"),
    }
    with pd.ExcelWriter(ruta, engine="openpyxl") as writer:
        for nombre, tabla in hojas.items():
            if isinstance(tabla, pd.DataFrame):
                tabla.to_excel(writer, sheet_name=nombre[:31], index=False)
    return ruta


# -----------------------------------------------------------------------------

# %% [markdown]
# ## 10. Función principal
# 
# La función `ejecutar_modelos` ejecuta la separación temporal, los modelos poblacionales, M2, M3, los diagnósticos y la exportación.
# 
# En este cuaderno, Isolation Forest utiliza `n_jobs=1`: como se entrenan muchos detectores pequeños (especialmente los 42 modelos individuales de M3), el paralelismo multiproceso puede añadir más sobrecarga que beneficio. Se puede cambiar después de medir el rendimiento en tu equipo.

# %%
# 8. Función principal
# -----------------------------------------------------------------------------

def ejecutar_modelos(
    df_diario: pd.DataFrame,
    variables_acusticas: Sequence[str],
    n_basal: int = 10,
    n_componentes: Sequence[int] = (2, 3, 4),
    umbrales: Sequence[float] = (2.0, 2.5, 3.0, 3.5),
    n_estimators: int = 200,
    n_estimators_m3: int = 100,
    semillas_m3: Sequence[int] = (42, 101, 202),
    random_state: int = 42,
    id_col: str = "subject#",
    time_col: str = "dia_seguimiento",
    exportar_excel: bool = True,
    ruta_excel: str = "Resultados_modelos_TFM_calibrados.xlsx",
) -> dict:
    """Ejecuta M1 estadístico/IF, M2 estadístico y M3 corregido.

    M3: panel común de 14 variables, normalización individual, StandardScaler +
    PCA compartida, IF por paciente y sensibilidad del tamaño basal. La
    calibración comparable OOF se ejecuta en la sección posterior del cuaderno.
    """
    variables = list(variables_acusticas)
    datos, basal, evaluacion = preparar_datos(
        df_diario, variables, n_basal, id_col, time_col
    )

    diagnostico = pd.DataFrame({
        "pacientes": [datos[id_col].nunique()],
        "observaciones_totales": [len(datos)],
        "observaciones_basales": [len(basal)],
        "observaciones_evaluacion": [len(evaluacion)],
        "jornadas_basales_por_paciente": [n_basal],
        "min_jornadas_paciente": [datos.groupby(id_col)[time_col].nunique().min()],
        "max_jornadas_paciente": [datos.groupby(id_col)[time_col].nunique().max()],
        "n_biomarcadores": [len(variables)],
    })

    # M1a: referencia estadística poblacional.
    m1_ref = construir_referencia_poblacional(basal, variables)
    m1_scores = puntuar_modelo_estadistico(
        evaluacion, m1_ref, variables, id_col, time_col, umbrales,
        modo="M1_estadistico_poblacional",
    )

    # M1b: Isolation Forest poblacional sin PCA.
    m1_if_raw_scores, modelo_m1_if_raw = ejecutar_if_poblacional_sin_pca(
        basal, evaluacion, variables, id_col, time_col,
        n_estimators, random_state,
    )

    # M1c: Isolation Forest poblacional con PCA.
    m1_if_pca_scores, m1_pca_varianza, modelos_m1_if_pca = ejecutar_if_poblacional_con_pca(
        basal, evaluacion, variables, id_col, time_col,
        n_componentes, n_estimators, random_state,
    )

    # M2: referencias estadísticas personalizadas.
    m2_refs = construir_referencias_individuales(basal, variables, id_col)
    m2_scores = puntuar_modelo_individual(
        evaluacion, m2_refs, variables, id_col, time_col, umbrales
    )
    m2_resumen_diario = resumir_detecciones_estadisticas(m2_scores, id_col, umbral=3.5)

    # M3: arquitectura corregida PCA compartida + IF individual.
    m3 = ejecutar_m3_corregido(
        datos=datos,
        basal=basal,
        evaluacion=evaluacion,
        referencias_m2=m2_refs,
        variables_originales=variables,
        n_basal=n_basal,
        n_componentes=n_componentes,
        n_estimators=n_estimators_m3,
        semillas=semillas_m3,
        id_col=id_col,
        time_col=time_col,
    )

    diagnostico_escalas = m2_refs[
        [id_col, "biomarcador", "metodo_escala", "escala_final"]
    ].copy()
    diagnostico_escalas["no_evaluable"] = diagnostico_escalas["escala_final"].isna()

    resultados = {
        "diagnostico_datos": diagnostico,
        "m1_ref": m1_ref,
        "m1_scores": m1_scores,
        "m1_if_raw_scores": m1_if_raw_scores,
        "m1_if_pca_scores": m1_if_pca_scores,
        "m1_pca_varianza": m1_pca_varianza,
        "m2_refs": m2_refs,
        "m2_scores": m2_scores,
        "m2_resumen_diario": m2_resumen_diario,
        "m3_refs": m3["referencias"],
        "m3_scores": m3["scores"],
        "m3_pca_varianza": m3["varianza"],
        "m3_pca_cargas": m3["cargas"],
        "m3_calibracion": m3["calibracion"],
        "m3_umbrales": m3["umbrales"],
        "m3_folds": m3["folds"],
        "m3_estabilidad": m3["estabilidad"],
        "m3_sensibilidad_scores": m3["sensibilidad_scores"],
        "m3_sensibilidad_varianza": m3["sensibilidad_varianza"],
        "m3_sensibilidad_resumen": m3["sensibilidad_resumen"],
        "m3_sensibilidad_rangos": m3["sensibilidad_rangos"],
        "m3_detecciones_paciente": m3["detecciones_paciente"],
        "m3_redundancia": m3["redundancia"],
        "m3_correlaciones": m3["correlaciones"],
        "m3_pares_correlacion": m3["pares_correlacion"],
        "m3_pca_comparacion": m3["pca_comparacion"],
        "m3_intervalos": m3["intervalos"],
        "m3_diagnostico": m3["diagnostico"],
        "m3_diagnostico_separacion": m3["diagnostico_separacion"],
        "diagnostico_escalas": diagnostico_escalas,
        "modelos": {
            "m1_if_raw": modelo_m1_if_raw,
            "m1_if_pca": modelos_m1_if_pca,
            "m3_if_pca_individual": m3["modelos"],
        },
        "datos": {"ordenados": datos, "basal": basal, "evaluacion": evaluacion},
    }

    if exportar_excel:
        resultados["archivo_excel"] = exportar_resultados_excel(resultados, ruta_excel)

    return resultados


if __name__ == "__main__":
    print(
        "Esta función se utiliza desde el cuaderno. Ejemplo:\n"
        "resultados = ejecutar_modelos(df_diario, variables_acusticas)"
    )


# %% [markdown]
# ## 11. Configuración del experimento
# 
# Configuración inicial recomendada para reproducir el diseño metodológico actual. Los parámetros no se consideran definitivos: se estudiará su sensibilidad en el análisis experimental.

# %%
N_BASAL = 10
N_COMPONENTES = (2, 3, 4)
UMBRALES = (2.0, 2.5, 3.0, 3.5)
N_ESTIMATORS = 200       # M1 poblacional
N_ESTIMATORS_M3 = 100    # M3 personalizado
SEMILLAS_M3 = (42, 101, 202)
RANDOM_STATE = 42
RUTA_EXCEL = "Resultados_modelos_TFM_FINAL_CALIBRADOS.xlsx"

print("Configuración:")
print(f"Jornadas basales: {N_BASAL}")
print(f"Componentes PCA: {N_COMPONENTES}")
print(f"Umbrales estadísticos: {UMBRALES}")
print(f"Árboles Isolation Forest M1: {N_ESTIMATORS}")
print(f"Árboles Isolation Forest M3: {N_ESTIMATORS_M3}")
print(f"Semillas M3: {SEMILLAS_M3}")
print(f"Semilla aleatoria M1: {RANDOM_STATE}")


# %% [markdown]
# ## 12. Ejecutar todos los modelos
# 
# La ejecución genera las referencias basales y las puntuaciones del periodo posterior. La exportación a Excel se realiza al terminar.

# %%
resultados = ejecutar_modelos(
    df_diario=df_diario,
    variables_acusticas=variables_acusticas,
    n_basal=N_BASAL,
    n_componentes=N_COMPONENTES,
    umbrales=UMBRALES,
    n_estimators=N_ESTIMATORS,
    n_estimators_m3=N_ESTIMATORS_M3,
    semillas_m3=SEMILLAS_M3,
    random_state=RANDOM_STATE,
    id_col="subject#",
    time_col="dia_seguimiento",
    exportar_excel=False,
    ruta_excel=RUTA_EXCEL,
)

print("Entrenamiento inicial de M1, M2 y M3 finalizado.")
print("No se exporta un Excel intermedio: la exportación definitiva se realiza después de la calibración OOF.")

# %% [markdown]
# ## 13. Calibración comparable y panel común de biomarcadores
# 
# Esta sección armoniza la comparación entre modelos. M1, M2 y M3 utilizan el mismo panel principal de 14 biomarcadores: se excluyen `Jitter:DDP` y `Shimmer:DDA` por su redundancia algebraica con `Jitter:RAP` y `Shimmer:APQ3`. Las transformaciones internas pueden ser diferentes porque forman parte de la metodología de cada modelo.
# 
# La calibración se realiza mediante diez particiones *leave-one-baseline-session-out*: en cada partición se reserva una jornada de cada paciente y los modelos se ajustan con las otras nueve. Así se obtienen puntuaciones basales fuera de muestra. Las otras nueve jornadas pueden incluir observaciones cronológicamente posteriores a la jornada reservada; por tanto, este procedimiento estima la distribución de puntuaciones dentro del periodo basal y no constituye una validación prospectiva de predicción temporal. Los modelos poblacionales se calibran con una distribución conjunta; M2 y M3 individual se comparan exclusivamente con la distribución del paciente correspondiente.
# 
# Se calcula un índice empírico de rareza:
# 
# \[
# R(s)=\frac{1+\sum_{j=1}^{n_{cal}}\mathbb{1}(s_j^{cal}\geq s)}{n_{cal}+1}
# \]
# 
# Cuanto menor es el índice, más inusual resulta la observación respecto a la referencia basal. Se utiliza inicialmente \(\alpha=0,10\). Con diez puntuaciones individuales, la resolución mínima es \(1/11\approx0,091\); por tanto, el criterio individual es muy discreto y equivale aproximadamente a superar el máximo de las diez puntuaciones basales. Este índice es una medida empírica de rareza, no una probabilidad clínica ni una garantía conformal exacta: las jornadas presentan dependencia temporal y los modelos OOF se entrenan con nueve observaciones, mientras que los definitivos utilizan diez.
# 
# Se incorpora un control adicional: un único Isolation Forest global sobre la misma representación normalizada individualmente y proyectada mediante PCA que utiliza M3. La comparación entre este control y los 42 detectores individuales permite estudiar más directamente el efecto de personalizar el detector, manteniendo constante la representación.
# 
# La calibración individual de M3 se realiza para la configuración principal de tres componentes y semilla 42. Las demás semillas se utilizan para estudiar la estabilidad de las puntuaciones continuas; sus alertas binarias no se comparan sin calibraciones OOF propias. La calibración se ejecuta una sola vez en esta sección; no se repite en el ajuste inicial de M3.

# %%
# 12B. Calibración comparable y panel común para M1, M2 y M3
# -----------------------------------------------------------------------------
# Esta sección reemplaza la interpretación de las etiquetas predict() y los
# umbrales globales 8/2 anteriores. Trabaja con el panel común de 14 variables.
# La calibración es empírica y aproximada; no constituye una garantía conformal
# ni una probabilidad clínica debido a la dependencia temporal de las jornadas.

from sklearn.preprocessing import StandardScaler

ID_COL_CAL = "subject#"
TIME_COL_CAL = "dia_seguimiento"
ALPHA_COMPARACION = 0.10

# M3: calibrar la configuración principal (3 componentes, semilla 42).
# Las semillas adicionales se utilizan para estabilidad de puntuaciones continuas,
# no para alertas binarias, porque una calibración OOF por semilla multiplicaría
# considerablemente el coste y el número de observaciones individuales sigue siendo 10.
SEMILLAS_M3_CALIBRACION = {3: [42]}

# Verificar que la misma lista de características llega a todos los modelos.
PANEL_COMUN = list(variables_acusticas)
if len(PANEL_COMUN) != 14:
    raise ValueError(
        "El panel principal debe contener 14 biomarcadores. "
        "Revisa la celda de carga de datos y la exclusión de Jitter:DDP y Shimmer:DDA."
    )


def _separar_fold_baseline(basal, fold, id_col=ID_COL_CAL, time_col=TIME_COL_CAL):
    """Retira una sesión basal por paciente; el resto del basal ajusta el fold.

    Es una calibración interna de puntuaciones, no una evaluación prospectiva:
    el conjunto de entrenamiento puede incluir jornadas posteriores a la sesión
    reservada dentro del propio periodo basal.
    """
    partes_train, partes_validacion = [], []
    for paciente, grupo in basal.groupby(id_col, sort=False):
        grupo = grupo.sort_values(time_col).reset_index(drop=True)
        if len(grupo) != N_BASAL:
            raise ValueError(
                "La calibración OOF requiere {} jornadas basales por paciente; "
                "{} tiene {}.".format(N_BASAL, paciente, len(grupo))
            )
        partes_train.append(grupo.drop(index=fold).copy())
        partes_validacion.append(grupo.iloc[[fold]].copy())
    return (
        pd.concat(partes_train, ignore_index=True),
        pd.concat(partes_validacion, ignore_index=True),
    )


def _puntuacion_estadistica_maximo(frame, referencias, variables, id_col=ID_COL_CAL):
    """Máximo |Z robusta| de los biomarcadores en cada observación paciente-día."""
    ref = referencias.set_index("biomarcador")
    scores = np.full(len(frame), np.nan, dtype=float)
    X = frame[list(variables)].to_numpy(dtype=float)
    z_abs = np.full_like(X, np.nan, dtype=float)
    for j, variable in enumerate(variables):
        centro = float(ref.loc[variable, "mediana"])
        escala = float(ref.loc[variable, "escala"])
        if np.isfinite(escala) and escala > 0:
            z_abs[:, j] = np.abs((X[:, j] - centro) / escala)
    scores = np.nanmax(z_abs, axis=1)
    return scores


def _puntuacion_individual_maximo(frame, referencias, variables, id_col=ID_COL_CAL):
    """Máximo |Z robusta| de las 14 características respecto al paciente."""
    ref = referencias.set_index([id_col, "biomarcador"])
    X = frame[list(variables)].to_numpy(dtype=float)
    scores = np.full(len(frame), np.nan, dtype=float)
    ids = frame[id_col].to_numpy()
    for i, paciente in enumerate(ids):
        z = []
        for j, variable in enumerate(variables):
            r = ref.loc[(paciente, variable)]
            escala = float(r["escala_final"]) if pd.notna(r["escala_final"]) else np.nan
            centro = float(r["mediana"]) if pd.notna(r["mediana"]) else np.nan
            if np.isfinite(escala) and escala > 0 and np.isfinite(centro):
                z.append(abs((X[i, j] - centro) / escala))
        if z:
            scores[i] = float(np.max(z))
    if not np.isfinite(scores).all():
        raise ValueError("M2 ha producido puntuaciones no estimables; revisa las escalas basales.")
    return scores


def _rareza_empirica(score, scores_calibracion):
    """Índice empírico de rareza; valores bajos indican observaciones más inusuales."""
    cal = np.asarray(scores_calibracion, dtype=float)
    cal = cal[np.isfinite(cal)]
    if len(cal) == 0 or not np.isfinite(score):
        return np.nan
    return float((1 + np.sum(cal >= score)) / (len(cal) + 1))


def _umbral_empirico(scores_calibracion, alpha=ALPHA_COMPARACION):
    """Umbral que reproduce p_emp <= alpha usando la resolución finita disponible."""
    cal = np.asarray(scores_calibracion, dtype=float)
    cal = np.sort(cal[np.isfinite(cal)])
    n = len(cal)
    if n == 0:
        return np.nan
    max_conteo = int(np.floor(alpha * (n + 1) - 1 + 1e-12))
    if max_conteo < 0:
        return np.inf
    indice = max(0, n - max_conteo - 1)
    return float(cal[indice])


def _registro_calibracion(filas, modelo, fold, validacion, scores,
                          n_componentes=None, seed=None):
    for (_, obs), score in zip(validacion.iterrows(), scores):
        fila = {
            ID_COL_CAL: obs[ID_COL_CAL],
            TIME_COL_CAL: obs[TIME_COL_CAL],
            "fold": int(fold + 1),
            "modelo": modelo,
            "score_calibracion": float(score),
        }
        if n_componentes is not None:
            fila["n_componentes"] = int(n_componentes)
        if seed is not None:
            fila["seed"] = int(seed)
        filas.append(fila)


def ejecutar_calibracion_oof_comparable(
    df_basal,
    variables,
    n_componentes=(2, 3, 4),
    semillas_m3=None,
    n_estimators_m1=200,
    n_estimators_m3=100,
    random_state=42,
):
    """Genera puntuaciones basales OOF para M1, M2, M3 y control global de M3.

    M1 estadístico/IF: una distribución de calibración global (420 scores).
    M2/M3 individual: diez puntuaciones OOF por paciente.
    M3-control: un IF global sobre la misma representación PCA individualizada.
    """
    if semillas_m3 is None:
        semillas_m3 = SEMILLAS_M3_CALIBRACION

    basal = df_basal.sort_values([ID_COL_CAL, TIME_COL_CAL]).reset_index(drop=True).copy()
    n_pacientes = basal[ID_COL_CAL].nunique()
    counts = basal.groupby(ID_COL_CAL)[TIME_COL_CAL].nunique()
    if n_pacientes != 42:
        warnings.warn("El número de pacientes no es 42: {}.".format(n_pacientes))
    if not (counts == N_BASAL).all():
        raise ValueError("Todas las personas deben tener exactamente N_BASAL jornadas en df_basal.")

    filas_cal = []
    diagnosticos_fold = []

    for fold in range(N_BASAL):
        print("Calibración OOF: fold {}/{}".format(fold + 1, N_BASAL), flush=True)
        train, hold = _separar_fold_baseline(basal, fold)

        # M1a: referencia estadística poblacional; score diario = max |Z robusta|.
        refs_global = construir_referencia_poblacional(train, variables)
        score_m1_stat = _puntuacion_estadistica_maximo(hold, refs_global, variables)
        _registro_calibracion(
            filas_cal, "M1_estadistico_poblacional", fold, hold, score_m1_stat
        )
        print("  M1 estadístico listo", flush=True)

        # M1b: Isolation Forest global sobre las 14 variables originales.
        if_global = crear_if(n_estimators=n_estimators_m1, random_state=random_state)
        if_global.fit(train[list(variables)].to_numpy(dtype=float))
        score_m1_if = -if_global.score_samples(hold[list(variables)].to_numpy(dtype=float))
        _registro_calibracion(
            filas_cal, "M1_IF_sin_PCA", fold, hold, score_m1_if,
            seed=random_state
        )
        print("  M1 IF sin PCA listo", flush=True)

        # M1c: RobustScaler + PCA poblacional + IF global; todo se ajusta dentro del fold.
        X_train = train[list(variables)].to_numpy(dtype=float)
        X_hold = hold[list(variables)].to_numpy(dtype=float)
        scaler_m1 = RobustScaler(quantile_range=(25.0, 75.0))
        X_train_s = scaler_m1.fit_transform(X_train)
        X_hold_s = scaler_m1.transform(X_hold)
        variacion = np.var(X_train_s, axis=0)
        mascara = variacion > 1e-12
        variables_fold = [v for v, ok in zip(variables, mascara) if ok]
        if len(variables_fold) < max(n_componentes):
            raise ValueError("No hay suficientes variables no constantes para la PCA poblacional.")
        X_train_s = X_train_s[:, mascara]
        X_hold_s = X_hold_s[:, mascara]
        for nc in n_componentes:
            pca_global = PCA(n_components=int(nc), svd_solver="full")
            T_train = pca_global.fit_transform(X_train_s)
            T_hold = pca_global.transform(X_hold_s)
            if_pca_global = crear_if(n_estimators=n_estimators_m1, random_state=random_state)
            if_pca_global.fit(T_train)
            score = -if_pca_global.score_samples(T_hold)
            _registro_calibracion(
                filas_cal, "M1_IF_PCA", fold, hold, score,
                n_componentes=nc, seed=random_state
            )

        print("  M1 IF PCA listo", flush=True)
        # M2: referencias personalizadas calculadas con 9 de las 10 jornadas.
        refs_ind = construir_referencias_individuales(train, variables, ID_COL_CAL)
        score_m2 = _puntuacion_individual_maximo(hold, refs_ind, variables)
        _registro_calibracion(
            filas_cal, "M2_estadistico_personalizado", fold, hold, score_m2
        )
        print("  M2 listo", flush=True)

        # M3: normalización individual + StandardScaler + PCA compartida.
        print("  Preparando M3: referencias, escalado y PCA...", flush=True)
        train_norm, validas_train, excluidas_train = normalizar_individualmente(
            train, refs_ind, variables, ID_COL_CAL
        )
        hold_norm, validas_hold, excluidas_hold = normalizar_individualmente(
            hold, refs_ind, variables, ID_COL_CAL
        )
        if list(validas_train) != list(variables) or list(validas_hold) != list(variables):
            raise ValueError(
                "En el fold {} no se pudieron mantener las 14 variables comunes para M3. "
                "Variables válidas train={}, holdout={}. Revisa MAD/IQR/Qn y escalas compartidas."
                .format(fold + 1, validas_train, validas_hold)
            )

        X_train_ind = train_norm[list(variables)].to_numpy(dtype=float)
        X_hold_ind = hold_norm[list(variables)].to_numpy(dtype=float)
        scaler_m3 = StandardScaler()
        X_train_std = scaler_m3.fit_transform(X_train_ind)
        X_hold_std = scaler_m3.transform(X_hold_ind)

        train_ids = train[ID_COL_CAL].to_numpy()
        hold_ids = hold[ID_COL_CAL].to_numpy()
        pacientes = list(pd.unique(train_ids))

        for nc in n_componentes:
            pca_m3 = PCA(n_components=int(nc), svd_solver="full")
            T_train_m3 = pca_m3.fit_transform(X_train_std)
            T_hold_m3 = pca_m3.transform(X_hold_std)

            # Control: un IF global sobre la misma PCA/normalización individual.
            print("  M3 PCA-{}: calibrando control global y detector individual...".format(nc), flush=True)
            if_control = crear_if(n_estimators=n_estimators_m3, random_state=random_state)
            if_control.fit(T_train_m3)
            score_control = -if_control.score_samples(T_hold_m3)
            _registro_calibracion(
                filas_cal, "M3_control_IF_global_PCA", fold, hold,
                score_control, n_componentes=nc, seed=random_state
            )

            # M3 principal: detector separado para cada paciente.
            for seed in semillas_m3.get(int(nc), []):
                score_pacientes = []
                for paciente in pacientes:
                    mask_train = train_ids == paciente
                    mask_hold = hold_ids == paciente
                    modelo = crear_if(n_estimators=n_estimators_m3, random_state=int(seed))
                    modelo.fit(T_train_m3[mask_train])
                    score = float(-modelo.score_samples(T_hold_m3[mask_hold])[0])
                    score_pacientes.append((paciente, score))
                # El fold tiene exactamente una jornada reservada por paciente.
                for paciente, score in score_pacientes:
                    obs = hold.loc[hold[ID_COL_CAL] == paciente].iloc[0]
                    fila = {
                        ID_COL_CAL: paciente,
                        TIME_COL_CAL: obs[TIME_COL_CAL],
                        "fold": int(fold + 1),
                        "modelo": "M3_IF_individual_PCA",
                        "n_componentes": int(nc),
                        "seed": int(seed),
                        "score_calibracion": float(score),
                    }
                    filas_cal.append(fila)

        print("  Fold {} completado".format(fold + 1), flush=True)
        diagnosticos_fold.append({
            "fold": int(fold + 1),
            "n_train_cohorte": int(len(train)),
            "n_cal_cohorte": int(len(hold)),
            "n_train_por_paciente": int(N_BASAL - 1),
            "n_cal_por_paciente": 1,
            "jornada_reservada_posicion": int(fold + 1),
            "variables_m3_validas": len(validas_train),
            "variables_m3_excluidas": ", ".join(excluidas_train + excluidas_hold),
        })

    print("Calibración OOF de los diez folds completada.", flush=True)
    calibracion = pd.DataFrame(filas_cal)
    diagnostico_folds = pd.DataFrame(diagnosticos_fold)
    return calibracion, diagnostico_folds


def _crear_diccionarios_calibracion(calibracion):
    """Construye referencias globales y por paciente, conservando la semilla cuando aplica."""
    globales = {}
    individuales = {}
    for modelo, grupo in calibracion.groupby("modelo"):
        if modelo == "M1_estadistico_poblacional":
            globales[(modelo, None, None)] = grupo["score_calibracion"].to_numpy(dtype=float)
        elif modelo == "M1_IF_sin_PCA":
            for seed, sub in grupo.groupby("seed", dropna=False):
                seed_key = int(seed) if pd.notna(seed) else None
                globales[(modelo, None, seed_key)] = sub["score_calibracion"].to_numpy(dtype=float)
        elif modelo in ("M1_IF_PCA", "M3_control_IF_global_PCA"):
            # La semilla forma parte de la clave para mantener trazabilidad
            # y evitar mezclar calibraciones de ejecuciones distintas.
            for (nc, seed), sub in grupo.groupby(
                ["n_componentes", "seed"], dropna=False
            ):
                seed_key = int(seed) if pd.notna(seed) else None
                globales[(modelo, int(nc), seed_key)] = sub["score_calibracion"].to_numpy(dtype=float)
        elif modelo == "M2_estadistico_personalizado":
            for pid, sub in grupo.groupby(ID_COL_CAL):
                individuales[(modelo, None, None, pid)] = sub["score_calibracion"].to_numpy(dtype=float)
        elif modelo == "M3_IF_individual_PCA":
            for (nc, seed, pid), sub in grupo.groupby(["n_componentes", "seed", ID_COL_CAL]):
                individuales[(modelo, int(nc), int(seed), pid)] = sub["score_calibracion"].to_numpy(dtype=float)
    return globales, individuales


def _calibrar_fila(score, scores_cal, modelo, n_componentes=None, seed=None,
                   paciente=None, alpha=ALPHA_COMPARACION, tipo="global"):
    rareza = _rareza_empirica(score, scores_cal)
    return {
        "modelo": modelo,
        "n_componentes": n_componentes,
        "seed": seed,
        "indice_rareza_empirico": rareza,
        "alpha_operativo": float(alpha),
        "alerta_calibrada": bool(rareza <= alpha) if np.isfinite(rareza) else False,
        "umbral_score_alpha": _umbral_empirico(scores_cal, alpha),
        "n_calibracion": int(len(scores_cal)),
        "resolucion_minima": float(1.0 / (len(scores_cal) + 1)),
        "tipo_calibracion": tipo,
    }


def construir_resultados_calibrados(resultados, calibracion, alpha=ALPHA_COMPARACION):
    """Convierte salidas de M1/M2/M3 a índices empíricos comparables."""
    globales, individuales = _crear_diccionarios_calibracion(calibracion)
    filas = []

    def agregar_global(tabla, modelo, score_col, nc=None, seed=None):
        seed_key = int(seed) if seed is not None and pd.notna(seed) else None
        for _, row in tabla.iterrows():
            key = (modelo, int(nc) if nc is not None else None, seed_key)
            cal = globales[key]
            met = _calibrar_fila(
                float(row[score_col]), cal, modelo,
                n_componentes=nc, seed=seed_key,
                alpha=alpha, tipo="global"
            )
            fila = {
                ID_COL_CAL: row[ID_COL_CAL], TIME_COL_CAL: row[TIME_COL_CAL],
                "score_anomalia": float(row[score_col]),
            }
            fila.update(met)
            if "n_mediciones" in row.index:
                fila["n_mediciones"] = row["n_mediciones"]
            filas.append(fila)

    def agregar_individual(tabla, modelo, score_col, nc=None, seed=None):
        for _, row in tabla.iterrows():
            pid = row[ID_COL_CAL]
            key = (modelo, int(nc) if nc is not None else None,
                   int(seed) if seed is not None else None, pid)
            cal = individuales[key]
            met = _calibrar_fila(
                float(row[score_col]), cal, modelo,
                n_componentes=nc, seed=seed, paciente=pid,
                alpha=alpha, tipo="individual"
            )
            fila = {
                ID_COL_CAL: pid, TIME_COL_CAL: row[TIME_COL_CAL],
                "score_anomalia": float(row[score_col]),
            }
            fila.update(met)
            if "n_mediciones" in row.index:
                fila["n_mediciones"] = row["n_mediciones"]
            filas.append(fila)

    # Resume el máximo |Z| por paciente-día y conserva n_mediciones.
    # La cantidad de grabaciones debe ser idéntica en las 14 filas de biomarcadores
    # que representan una misma jornada; si no, se detiene la exportación para
    # evitar asignar un recuento ambiguo.
    def resumir_score_diario(tabla):
        claves = [ID_COL_CAL, TIME_COL_CAL]
        if "n_mediciones" in tabla.columns:
            recuentos = tabla.groupby(claves)["n_mediciones"].nunique(dropna=False)
            if (recuentos > 1).any():
                raise ValueError(
                    "n_mediciones no es constante dentro de algunas jornadas paciente-día. "
                    "Revisa la tabla de puntuaciones antes de calibrar."
                )
            return tabla.groupby(claves, as_index=False).agg(
                score_anomalia=("abs_z_robusto", "max"),
                n_mediciones=("n_mediciones", "first"),
            )
        return tabla.groupby(claves, as_index=False).agg(
            score_anomalia=("abs_z_robusto", "max")
        )

    # M1a: máximo de las 14 |Z robustas| por paciente-día.
    m1_stat = resumir_score_diario(resultados["m1_scores"])
    agregar_global(m1_stat, "M1_estadistico_poblacional", "score_anomalia")

    # M1b: Isolation Forest poblacional sin PCA.
    m1_raw = resultados["m1_if_raw_scores"].copy()
    agregar_global(
        m1_raw, "M1_IF_sin_PCA", "anomaly_score", seed=RANDOM_STATE
    )

    # M1c: Isolation Forest poblacional con PCA.
    m1_pca_scores = resultados["m1_if_pca_scores"].copy()
    for nc, grupo in m1_pca_scores.groupby("n_componentes"):
        agregar_global(
            grupo, "M1_IF_PCA", "anomaly_score",
            nc=int(nc), seed=RANDOM_STATE
        )

    # M2: máximo de las 14 |Z robustas| individuales por paciente-día.
    m2 = resumir_score_diario(resultados["m2_scores"])
    agregar_individual(m2, "M2_estadistico_personalizado", "score_anomalia")

    # M3: solo las combinaciones componente/semilla que tengan calibración OOF.
    m3 = resultados["m3_scores"].copy()
    for (nc, seed), grupo in m3.groupby(["n_componentes", "seed"]):
        if ("M3_IF_individual_PCA", int(nc), int(seed), grupo[ID_COL_CAL].iloc[0]) not in individuales:
            continue
        agregar_individual(
            grupo, "M3_IF_individual_PCA", "anomaly_score",
            nc=int(nc), seed=int(seed)
        )

    # Control: PCA con normalización individual, pero un único IF poblacional.
    if "m3_control_scores" in resultados:
        control = resultados["m3_control_scores"]
        if "seed" not in control.columns:
            raise KeyError(
                "m3_control_scores debe incluir la semilla del Isolation Forest para "
                "mantener la trazabilidad de M3-control."
            )
        for (nc, seed), grupo in control.groupby(["n_componentes", "seed"]):
            agregar_global(
                grupo, "M3_control_IF_global_PCA", "anomaly_score",
                nc=int(nc), seed=int(seed)
            )

    final = pd.DataFrame(filas)
    final = final.sort_values(
        ["modelo", "n_componentes", "seed", ID_COL_CAL, TIME_COL_CAL],
        na_position="first"
    ).reset_index(drop=True)
    return final


def resumir_resultados_calibrados(tabla):
    resumen = tabla.groupby(["modelo", "n_componentes", "seed"], dropna=False).agg(
        n_jornadas=("alerta_calibrada", "size"),
        n_alertas=("alerta_calibrada", "sum"),
        tasa_alerta=("alerta_calibrada", "mean"),
        n_pacientes=(ID_COL_CAL, "nunique"),
        mediana_rareza=("indice_rareza_empirico", "median"),
        n_calibracion_min=("n_calibracion", "min"),
        n_calibracion_max=("n_calibracion", "max"),
        resolucion_minima_min=("resolucion_minima", "min"),
    ).reset_index()
    return resumen


def resumir_por_paciente_calibrado(tabla):
    return tabla.groupby(
        ["modelo", "n_componentes", "seed", ID_COL_CAL], dropna=False
    ).agg(
        jornadas_evaluadas=("alerta_calibrada", "size"),
        alertas=("alerta_calibrada", "sum"),
        tasa_alerta=("alerta_calibrada", "mean"),
        rareza_minima=("indice_rareza_empirico", "min"),
        rareza_mediana=("indice_rareza_empirico", "median"),
    ).reset_index()


def construir_control_m3_global(resultados, variables, n_componentes, n_estimators, seed):
    """Entrena control global usando exactamente la representación PCA de M3."""
    basal = resultados["datos"]["basal"]
    evaluacion = resultados["datos"]["evaluacion"]
    refs = resultados["m3_refs"]
    basal_norm, validas_b, excluidas_b = normalizar_individualmente(
        basal, refs, variables, ID_COL_CAL
    )
    eval_norm, validas_e, excluidas_e = normalizar_individualmente(
        evaluacion, refs, variables, ID_COL_CAL
    )
    if list(validas_b) != list(variables) or list(validas_e) != list(variables):
        raise ValueError("El control M3 no dispone del panel común completo en la transformación final.")

    scaler = StandardScaler()
    Xb = scaler.fit_transform(basal_norm[list(variables)].to_numpy(dtype=float))
    Xe = scaler.transform(eval_norm[list(variables)].to_numpy(dtype=float))
    pca = PCA(n_components=int(n_componentes), svd_solver="full")
    Tb = pca.fit_transform(Xb)
    Te = pca.transform(Xe)
    modelo = crear_if(n_estimators=n_estimators, random_state=int(seed))
    modelo.fit(Tb)
    scores = -modelo.score_samples(Te)

    columnas = [ID_COL_CAL, TIME_COL_CAL]
    if "n_mediciones" in evaluacion.columns:
        columnas.append("n_mediciones")
    tabla_scores = evaluacion[columnas].copy().reset_index(drop=True)
    tabla_scores["modelo"] = "M3_control_IF_global_PCA"
    tabla_scores["n_componentes"] = int(n_componentes)
    tabla_scores["seed"] = int(seed)
    tabla_scores["anomaly_score"] = scores
    objeto = {
        "scaler": scaler, "pca": pca, "if": modelo,
        "variables_utilizadas": list(variables),
    }
    return tabla_scores, objeto


# Auditoría del panel común antes de calibrar.
if list(variables_acusticas) != list(PANEL_COMUN):
    raise RuntimeError("El panel de variables no coincide con el panel común configurado.")
if len(PANEL_COMUN) != 14 or len(set(PANEL_COMUN)) != 14:
    raise RuntimeError("El panel común debe contener 14 variables distintas.")
for clave, tabla in {
    "M1 estadístico": resultados["m1_scores"],
    "M2 estadístico": resultados["m2_scores"],
}.items():
    encontradas = set(tabla["biomarcador"].unique())
    if encontradas != set(PANEL_COMUN):
        raise RuntimeError("{} no utiliza exactamente el panel común.".format(clave))
if set(resultados["m3_refs"]["biomarcador"].unique()) != set(PANEL_COMUN):
    raise RuntimeError("M3 no utiliza exactamente el panel común.")

# Ejecutar calibración OOF: 10 folds, una jornada basal reservada por paciente y fold.
print("Ejecutando calibración OOF comparable para M1, M2 y M3...")
calibracion_oof, diagnostico_folds_oof = ejecutar_calibracion_oof_comparable(
    df_basal=resultados["datos"]["basal"],
    variables=PANEL_COMUN,
    n_componentes=N_COMPONENTES,
    semillas_m3=SEMILLAS_M3_CALIBRACION,
    n_estimators_m1=N_ESTIMATORS,
    n_estimators_m3=N_ESTIMATORS_M3,
    random_state=RANDOM_STATE,
)

# Entrenar los controles M3 globales sobre las mismas representaciones finales que M3 individual.
control_scores = []
control_modelos = {}
for nc in N_COMPONENTES:
    tabla_control, objeto_control = construir_control_m3_global(
        resultados, PANEL_COMUN, nc, N_ESTIMATORS_M3, RANDOM_STATE
    )
    control_scores.append(tabla_control)
    control_modelos[int(nc)] = objeto_control
resultados["m3_control_scores"] = pd.concat(control_scores, ignore_index=True)
resultados["modelos"]["m3_control_if_global_pca"] = control_modelos

# Conservar la semilla de los Isolation Forest poblacionales en sus hojas de salida.
# Ambos modelos M1 se entrenan con RANDOM_STATE=42.
resultados["m1_if_raw_scores"] = resultados["m1_if_raw_scores"].copy()
resultados["m1_if_raw_scores"]["seed"] = int(RANDOM_STATE)
resultados["m1_if_pca_scores"] = resultados["m1_if_pca_scores"].copy()
resultados["m1_if_pca_scores"]["seed"] = int(RANDOM_STATE)

# Aplicar la calibración a las puntuaciones de evaluación.
resultados_calibrados = construir_resultados_calibrados(
    resultados, calibracion_oof, alpha=ALPHA_COMPARACION
)
resumen_calibrado = resumir_resultados_calibrados(resultados_calibrados)
resumen_paciente_calibrado = resumir_por_paciente_calibrado(resultados_calibrados)

# Crear tablas de calibración respetando el nivel de cada referencia:
# M1 y M3-control tienen una única distribución global; M2 y M3 individual
# conservan una distribución independiente por paciente.
MODELOS_CALIBRACION_GLOBAL = {
    "M1_estadistico_poblacional",
    "M1_IF_sin_PCA",
    "M1_IF_PCA",
    "M3_control_IF_global_PCA",
}

resumen_calibracion_rows = []
umbrales_calibracion_rows = []
for (modelo_cal, ncomp_cal, seed_cal), grupo_modelo in calibracion_oof.groupby(
    ["modelo", "n_componentes", "seed"], dropna=False
):
    if modelo_cal in MODELOS_CALIBRACION_GLOBAL:
        grupos_nivel = [(None, grupo_modelo)]
        nivel = "global"
    else:
        grupos_nivel = list(grupo_modelo.groupby(ID_COL_CAL, sort=False))
        nivel = "individual"

    for paciente_cal, sub in grupos_nivel:
        scores_cal = sub["score_calibracion"].to_numpy(dtype=float)
        n_scores = int(np.isfinite(scores_cal).sum())
        base_fila = {
            "modelo": modelo_cal,
            "n_componentes": ncomp_cal,
            "seed": seed_cal,
            "nivel_calibracion": nivel,
            "n_scores_calibracion": n_scores,
            "minimo_score": float(np.nanmin(scores_cal)),
            "mediana_score": float(np.nanmedian(scores_cal)),
            "maximo_score": float(np.nanmax(scores_cal)),
            "resolucion_minima": 1.0 / (n_scores + 1),
        }
        if paciente_cal is not None:
            base_fila[ID_COL_CAL] = paciente_cal
        resumen_calibracion_rows.append(base_fila)

        qvals = np.nanquantile(scores_cal, [0.90, 0.95, 0.975])
        fila_q = {
            "modelo": modelo_cal,
            "n_componentes": ncomp_cal,
            "seed": seed_cal,
            "nivel_calibracion": nivel,
            "n_scores_calibracion": n_scores,
            "q90": float(qvals[0]),
            "q95": float(qvals[1]),
            "q975": float(qvals[2]),
        }
        if paciente_cal is not None:
            fila_q[ID_COL_CAL] = paciente_cal
        umbrales_calibracion_rows.append(fila_q)

resumen_calibracion = pd.DataFrame(resumen_calibracion_rows)
umbrales_calibracion = pd.DataFrame(umbrales_calibracion_rows)

# Incorporar rareza y alertas en la tabla M3 principal (todas las semillas calibradas).
m3_calibrado = resultados_calibrados[
    resultados_calibrados["modelo"] == "M3_IF_individual_PCA"
].copy()
claves_m3 = [ID_COL_CAL, TIME_COL_CAL, "n_componentes", "seed"]
cols_cal_m3 = claves_m3 + ["indice_rareza_empirico", "alerta_calibrada", "umbral_score_alpha", "n_calibracion", "resolucion_minima"]
m3_original = resultados["m3_scores"].drop(
    columns=[c for c in resultados["m3_scores"].columns if c.startswith("threshold_") or c.startswith("flag_q")],
    errors="ignore"
).copy()
m3_original = m3_original.merge(
    m3_calibrado[cols_cal_m3], on=claves_m3, how="left", validate="one_to_one"
)
resultados["m3_scores"] = m3_original

# Estabilidad: comparar puntuaciones continuas de las semillas disponibles.
# La clasificación binaria se calibra solo para la semilla principal (42); por
# ello no se calcula Jaccard entre semillas sin calibraciones OOF equivalentes.
raw_m3_for_stability = resultados["m3_scores"].copy()
estabilidad_rows = []
sub3_raw = raw_m3_for_stability[raw_m3_for_stability["n_componentes"] == 3].copy()
semillas_presentes = sorted(sub3_raw["seed"].dropna().unique())
for i, s1 in enumerate(semillas_presentes):
    for s2 in semillas_presentes[i + 1:]:
        a = sub3_raw[sub3_raw["seed"] == s1].sort_values([ID_COL_CAL, TIME_COL_CAL])
        b = sub3_raw[sub3_raw["seed"] == s2].sort_values([ID_COL_CAL, TIME_COL_CAL])
        unido = a[[ID_COL_CAL, TIME_COL_CAL, "anomaly_score"]].merge(
            b[[ID_COL_CAL, TIME_COL_CAL, "anomaly_score"]],
            on=[ID_COL_CAL, TIME_COL_CAL], suffixes=("_s1", "_s2"), validate="one_to_one"
        )
        corr = unido["anomaly_score_s1"].corr(unido["anomaly_score_s2"], method="spearman")
        estabilidad_rows.append({
            "n_componentes": 3, "seed_1": int(s1), "seed_2": int(s2),
            "spearman_scores": float(corr) if pd.notna(corr) else np.nan,
            "jaccard_alertas_calibradas": np.nan,
            "nota": "Jaccard no calculado: la calibración OOF binaria se realiza solo para seed 42.",
        })
# Guardar estabilidad de las puntuaciones continuas entre semillas.
resultados["m3_estabilidad_comparable"] = pd.DataFrame(estabilidad_rows)

# Resumen de detecciones personalizadas para el modelo M3 principal (3 componentes, semilla 42).
m3_principal = m3_original[
    (m3_original["n_componentes"] == 3) &
    (m3_original["seed"] == int(SEMILLAS_M3[0]))
].copy()
resultados["m3_detecciones_paciente_calibradas"] = m3_principal.groupby(
    ID_COL_CAL, as_index=False
).agg(
    n_jornadas_evaluadas=("alerta_calibrada", "size"),
    n_alertas=("alerta_calibrada", "sum"),
    tasa_alerta=("alerta_calibrada", "mean"),
    rareza_minima=("indice_rareza_empirico", "min"),
    score_mediano=("anomaly_score", "median"),
    score_maximo=("anomaly_score", "max"),
)

# Sobrescribir las salidas de calibración antigua (2 observaciones/paciente) por las OOF.
resultados["m3_calibracion"] = calibracion_oof[
    (calibracion_oof["modelo"] == "M3_IF_individual_PCA")
].copy()
resultados["m3_umbrales"] = umbrales_calibracion[
    umbrales_calibracion["modelo"] == "M3_IF_individual_PCA"
].copy()
resultados["m3_folds"] = diagnostico_folds_oof.copy()
resultados["resultados_calibrados"] = resultados_calibrados
resultados["calibracion_comparable"] = {
    "calibracion_oof": calibracion_oof,
    "diagnostico_folds": diagnostico_folds_oof,
    "resumen_calibracion": resumen_calibracion,
    "umbrales_calibracion": umbrales_calibracion,
    "resultados_calibrados": resultados_calibrados,
    "resumen_calibrado": resumen_calibrado,
    "resumen_paciente": resumen_paciente_calibrado,
    "estabilidad_m3": resultados["m3_estabilidad_comparable"],
    "alpha": ALPHA_COMPARACION,
    "panel_comun": list(PANEL_COMUN),
}

# Exportación completa de los resultados comparables.
def exportar_excel_calibrado(resultados, ruta="Resultados_modelos_TFM_FINAL_CALIBRADOS.xlsx"):
    hojas = {
        "Diagnostico_datos": resultados.get("diagnostico_datos"),
        "Panel_comun": pd.DataFrame({"biomarcador": PANEL_COMUN}),
        "M1_estadistico_ref": resultados.get("m1_ref"),
        "M1_estadistico_scores": resultados.get("m1_scores"),
        "M1_IF_sin_PCA": resultados.get("m1_if_raw_scores"),
        "M1_IF_con_PCA": resultados.get("m1_if_pca_scores"),
        "M1_PCA_varianza": resultados.get("m1_pca_varianza"),
        "M2_referencias": resultados.get("m2_refs"),
        "M2_scores": resultados.get("m2_scores"),
        "M3_IF_individual": resultados.get("m3_scores"),
        "M3_PCA_varianza": resultados.get("m3_pca_varianza"),
        "M3_PCA_cargas": resultados.get("m3_pca_cargas"),
        "M3_control_IF_global": resultados.get("m3_control_scores"),
        "Calibracion_OOF": resultados["calibracion_comparable"]["calibracion_oof"],
        "M3_Calibracion": resultados["calibracion_comparable"]["calibracion_oof"].loc[
            resultados["calibracion_comparable"]["calibracion_oof"]["modelo"] == "M3_IF_individual_PCA"
        ],
        "M3_Control_calibracion": resultados["calibracion_comparable"]["calibracion_oof"].loc[
            resultados["calibracion_comparable"]["calibracion_oof"]["modelo"] == "M3_control_IF_global_PCA"
        ],
        "Diagnostico_folds": resultados["calibracion_comparable"]["diagnostico_folds"],
        "M3_Folds": resultados["calibracion_comparable"]["diagnostico_folds"],
        "Calibracion_resumen": resultados["calibracion_comparable"]["resumen_calibracion"],
        "Umbrales_calibracion": resultados["calibracion_comparable"]["umbrales_calibracion"],
        "M3_Umbrales": resultados["calibracion_comparable"]["umbrales_calibracion"].loc[
            resultados["calibracion_comparable"]["umbrales_calibracion"]["modelo"] == "M3_IF_individual_PCA"
        ],
        "Resultados_calibrados": resultados["calibracion_comparable"]["resultados_calibrados"],
        "M3_Resultados_calibrados": resultados["calibracion_comparable"]["resultados_calibrados"].loc[
            resultados["calibracion_comparable"]["resultados_calibrados"]["modelo"] == "M3_IF_individual_PCA"
        ],
        "M3_Control_resultados": resultados["calibracion_comparable"]["resultados_calibrados"].loc[
            resultados["calibracion_comparable"]["resultados_calibrados"]["modelo"] == "M3_control_IF_global_PCA"
        ],
        "Resumen_modelos": resultados["calibracion_comparable"]["resumen_calibrado"],
        "Resumen_paciente": resultados["calibracion_comparable"]["resumen_paciente"],
        "M3_estabilidad": resultados["m3_estabilidad_comparable"],
        "M3_detecciones_paciente": resultados["m3_detecciones_paciente_calibradas"],
        "Sensibilidad_basal": resultados.get("m3_sensibilidad_resumen"),
        "Intervalos_temporales": resultados.get("m3_intervalos"),
    }
    with pd.ExcelWriter(ruta, engine="openpyxl") as writer:
        for nombre, tabla in hojas.items():
            if isinstance(tabla, pd.DataFrame):
                tabla.to_excel(writer, sheet_name=nombre[:31], index=False)
    return ruta


RUTA_EXCEL_CALIBRADO = RUTA_EXCEL
resultados["archivo_excel_calibrado"] = exportar_excel_calibrado(
    resultados, RUTA_EXCEL_CALIBRADO
)

print("Calibración comparable terminada.")
print("Panel común ({} biomarcadores):".format(len(PANEL_COMUN)))
print(PANEL_COMUN)
print("\nResumen de modelos con alpha = {:.2f}:".format(ALPHA_COMPARACION))
display(resumen_calibrado)
print("\nResolución mínima de la calibración individual:", 1.0 / (N_BASAL + 1))
print("Con 10 puntuaciones por paciente, alpha=0.10 equivale en la práctica a superar la puntuación máxima basal, sin empates.")
print("\nEstabilidad M3 (3 componentes):")
display(resultados["m3_estabilidad_comparable"])
print("\nExcel exportado:", resultados["archivo_excel_calibrado"])


# %% [markdown]
# ## Comprobación de la exportación final
# 
# Esta celda verifica que el Excel definitivo contiene las tablas de calibración OOF y los resultados de M3. Si alguna hoja esencial está vacía, la ejecución se detiene con un error explícito.

# %% [markdown]
# ### Nota de exportación (versión corregida)
# La exportación conserva `n_mediciones` al agregar las puntuaciones estadísticas M1 y M2 por paciente-jornada. También conserva la semilla del Isolation Forest del control global M3 en los resultados calibrados y la utiliza para seleccionar su distribución de calibración. La última celda comprueba ambas condiciones y detiene la ejecución si vuelven a faltar.
# 

# %%
from pathlib import Path
import pandas as pd

ruta_final = Path(resultados["archivo_excel_calibrado"]).resolve()
if not ruta_final.exists():
    raise FileNotFoundError("No se ha encontrado el Excel final: {}".format(ruta_final))

hojas_obligatorias = {
    "Calibracion_OOF": 1,
    "M3_Calibracion": 1,
    "M3_Umbrales": 1,
    "M3_Folds": 1,
    "M3_Resultados_calibrados": 1,
    "M3_IF_individual": 1,
}

resumen_hojas = []
with pd.ExcelFile(ruta_final) as xls:
    nombres = set(xls.sheet_names)
    faltantes = [nombre for nombre in hojas_obligatorias if nombre not in nombres]
    if faltantes:
        raise RuntimeError("Faltan hojas obligatorias en el Excel: {}".format(faltantes))

    for nombre, minimo_filas in hojas_obligatorias.items():
        tabla = pd.read_excel(xls, sheet_name=nombre)
        n_filas = len(tabla)
        resumen_hojas.append({
            "hoja": nombre,
            "filas_datos": n_filas,
            "columnas": len(tabla.columns),
            "estado": "OK" if n_filas >= minimo_filas else "VACÍA",
        })
        if n_filas < minimo_filas:
            raise RuntimeError(
                "La hoja {} está vacía. Revisa la calibración y la exportación.".format(nombre)
            )

# Comprobaciones específicas de los dos problemas de exportación detectados.
tabla_calibrada = pd.read_excel(ruta_final, sheet_name="Resultados_calibrados")
modelos_estadisticos = {
    "M1_estadistico_poblacional",
    "M2_estadistico_personalizado",
}
mascara_estadisticos = tabla_calibrada["modelo"].isin(modelos_estadisticos)
if not mascara_estadisticos.any():
    raise RuntimeError("No se encontraron filas de M1/M2 estadístico en Resultados_calibrados.")
if "n_mediciones" not in tabla_calibrada.columns:
    raise RuntimeError("Resultados_calibrados no contiene la columna n_mediciones.")
if tabla_calibrada.loc[mascara_estadisticos, "n_mediciones"].isna().any():
    raise RuntimeError(
        "La exportación ha dejado n_mediciones vacío en M1/M2 estadístico. "
        "Revisa resumir_score_diario()."
    )

tabla_control = pd.read_excel(ruta_final, sheet_name="M3_Control_resultados")
tabla_control_origen = pd.read_excel(ruta_final, sheet_name="M3_control_IF_global")
for nombre, tabla in [
    ("M3_Control_resultados", tabla_control),
    ("M3_control_IF_global", tabla_control_origen),
]:
    if "seed" not in tabla.columns or tabla["seed"].isna().any():
        raise RuntimeError("La hoja {} no conserva la semilla del modelo.".format(nombre))
semillas_resultados = set(pd.to_numeric(tabla_control["seed"], errors="coerce").dropna().astype(int))
semillas_origen = set(pd.to_numeric(tabla_control_origen["seed"], errors="coerce").dropna().astype(int))
if semillas_resultados != semillas_origen:
    raise RuntimeError(
        "La semilla de M3-control no coincide entre las puntuaciones originales y "
        "los resultados calibrados: {} frente a {}.".format(
            semillas_origen, semillas_resultados
        )
    )

resumen_exportacion = pd.DataFrame(resumen_hojas)
display(resumen_exportacion)

print("Exportación comprobada correctamente.")
# La semilla de M1-IF también debe aparecer en puntuaciones, calibración y resultados.
for nombre in ["M1_IF_sin_PCA", "M1_IF_con_PCA"]:
    tabla_m1_if = pd.read_excel(ruta_final, sheet_name=nombre)
    if "seed" not in tabla_m1_if.columns:
        raise RuntimeError("La hoja {} no conserva la semilla de M1-IF.".format(nombre))
    semillas_m1 = set(pd.to_numeric(tabla_m1_if["seed"], errors="coerce").dropna().astype(int))
    if semillas_m1 != {int(RANDOM_STATE)} or tabla_m1_if["seed"].isna().any():
        raise RuntimeError("La semilla de M1-IF en {} no coincide con RANDOM_STATE={}.".format(nombre, RANDOM_STATE))

tabla_oof = pd.read_excel(ruta_final, sheet_name="Calibracion_OOF")
mascara_oof_m1 = tabla_oof["modelo"].isin(["M1_IF_sin_PCA", "M1_IF_PCA"])
if tabla_oof.loc[mascara_oof_m1, "seed"].isna().any():
    raise RuntimeError("La calibración OOF de M1-IF no conserva la semilla.")
semillas_oof_m1 = set(pd.to_numeric(tabla_oof.loc[mascara_oof_m1, "seed"], errors="coerce").dropna().astype(int))
if semillas_oof_m1 != {int(RANDOM_STATE)}:
    raise RuntimeError("La semilla OOF de M1-IF no coincide con RANDOM_STATE.")

tabla_m1_cal = tabla_calibrada[
    tabla_calibrada["modelo"].isin(["M1_IF_sin_PCA", "M1_IF_PCA"])
]
if tabla_m1_cal["seed"].isna().any():
    raise RuntimeError("Resultados_calibrados no conserva la semilla de M1-IF.")
semillas_resultados_m1 = set(pd.to_numeric(tabla_m1_cal["seed"], errors="coerce").dropna().astype(int))
if semillas_resultados_m1 != {int(RANDOM_STATE)}:
    raise RuntimeError("La semilla de M1-IF en resultados calibrados no coincide con RANDOM_STATE.")

print("Comprobado: n_mediciones en M1/M2 y semillas en M1-IF y M3-control.")
print("Archivo final:", ruta_final)


# %% [markdown]
# ## 14. Diagnósticos, calibración y comparación de modelos
# 
# Revisa la redundancia de las variables, las cargas de PCA, las puntuaciones de calibración OOF y los umbrales descriptivos. La variable `alerta_calibrada` es el criterio de rareza empírica a alpha=0,10; no es una etiqueta clínica.

# %%
print("Diagnóstico de redundancia:")
display(resultados["m3_redundancia"])

print("Pares de biomarcadores con mayor correlación basal:")
display(resultados["m3_pares_correlacion"].head(15))

print("Varianza explicada de M3:")
display(resultados["m3_pca_varianza"])

print("Calibración OOF de M3 (10 jornadas reservadas por paciente y configuración):")
display(resultados["m3_calibracion"].head(20))

print("Umbrales descriptivos por paciente y configuración:")
display(resultados["m3_umbrales"].head(20))

print("Resumen comparable de todos los modelos:")
display(resultados["calibracion_comparable"]["resumen_calibrado"])


# %% [markdown]
# ## 15. Estabilidad de M3 frente a distintas semillas
# 
# Para la configuración de tres componentes se comparan las puntuaciones continuas mediante correlación de Spearman. La calibración binaria OOF se realiza únicamente para la semilla principal (42); por ello, no se calcula el índice Jaccard de alertas entre semillas sin calibraciones OOF propias. Esta decisión evita aplicar umbrales brutos de un detector a otros detectores con posibles escalas diferentes.

# %%
display(resultados["m3_estabilidad_comparable"])

# %% [markdown]
# ## 16. Sensibilidad al tamaño del periodo basal
# 
# Se comparan periodos basales de 5, 8 y 10 jornadas manteniendo común la ventana de evaluación: se evalúan las mismas jornadas posteriores a la décima observación registrada. Para los periodos de 5 y 8 jornadas, las jornadas intermedias hasta la 10 no se utilizan ni para entrenar ni para evaluar en este análisis. Las puntuaciones se comparan por su distribución y orden, sin aplicarles automáticamente la calibración OOF del modelo basal de 10 jornadas.

# %%
display(resultados["m3_sensibilidad_resumen"])
display(resultados["m3_sensibilidad_rangos"])


# %% [markdown]
# ## 17. Revisar la separación basal y de evaluación
# 
# Comprueba que el número de observaciones basales sea igual al número de pacientes multiplicado por el tamaño basal configurado. Revisa también cuántas jornadas quedan para evaluar en cada paciente.

# %%
display(resultados["diagnostico_datos"])

resumen_jornadas = (
    resultados["datos"]["ordenados"]
    .groupby("subject#")["dia_seguimiento"]
    .nunique()
    .rename("jornadas_totales")
    .to_frame()
)
resumen_jornadas["jornadas_evaluacion"] = resumen_jornadas["jornadas_totales"] - N_BASAL
display(resumen_jornadas.describe())
display(resumen_jornadas.sort_values("jornadas_totales").head(10))

# %% [markdown]
# ## 18. Revisar las escalas individuales de M2 y M3
# 
# Esta comprobación permite saber cuántas referencias se han calculado mediante MAD, IQR, Qn o escala intraindividual compartida, y cuántas no han podido estimarse.

# %%
print("Métodos de escala final en M2:")
display(resultados["m2_refs"]["metodo_escala_final"].value_counts(dropna=False).to_frame("n_referencias"))

print("Biomarcadores excluidos de M3:")
print(resultados["modelos"]["m3_if_pca_individual"]["variables_excluidas"])

display(
    resultados["diagnostico_escalas"]
    .groupby(["biomarcador", "metodo_escala"], dropna=False)
    .size()
    .rename("n")
    .reset_index()
)

# %% [markdown]
# ## 19. Revisar la varianza explicada por PCA
# 
# Se comparan las configuraciones poblacional y personalizada. M1c utiliza escalado poblacional, mientras que M3 utiliza normalización individual antes de ajustar la PCA compartida. El control M3 global utiliza exactamente la misma representación que M3 individual.

# %%
display(resultados["m1_pca_varianza"])
display(resultados["m3_pca_varianza"])

# %% [markdown]
# ## 21. Resumen descriptivo de Isolation Forest y resultados calibrados
# 
# Las etiquetas devueltas por `predict()` con `contamination="auto"` se conservan únicamente como diagnóstico del algoritmo y no se utilizan para comparar los modelos. La comparación principal se basa en los índices empíricos de rareza y las alertas calibradas que se calculan en la sección 13.

# %%
print("Puntuaciones continuas de Isolation Forest:")
tablas_if = {
    "M1_IF_sin_PCA": resultados["m1_if_raw_scores"],
    "M1_IF_con_PCA": resultados["m1_if_pca_scores"],
    "M3_IF_personalizado_PCA": resultados["m3_scores"],
    "M3_control_IF_global_PCA": resultados.get("m3_control_scores", pd.DataFrame()),
}
resumen_if = []
for nombre, tabla in tablas_if.items():
    if tabla is None or tabla.empty:
        continue
    claves = [c for c in ["modelo", "n_componentes", "seed"] if c in tabla.columns]
    for clave, grupo in tabla.groupby(claves, dropna=False):
        if not isinstance(clave, tuple):
            clave = (clave,)
        fila = dict(zip(claves, clave))
        fila.update({
            "n_observaciones": int(grupo["anomaly_score"].size),
            "media_score": float(grupo["anomaly_score"].mean()),
            "mediana_score": float(grupo["anomaly_score"].median()),
            "q95_score": float(grupo["anomaly_score"].quantile(0.95)),
        })
        resumen_if.append(fila)

resumen_if = pd.DataFrame(resumen_if)
display(resumen_if)

print("Resultados comparables mediante calibración empírica:")
display(resultados["calibracion_comparable"]["resumen_calibrado"])
print("Resumen de alertas por paciente:")
display(resultados["calibracion_comparable"]["resumen_paciente"].head(42))

# %% [markdown]
# ## 21. Visualización opcional: evolución de un biomarcador en M2
# 
# Modifica `PACIENTE_EJEMPLO` y `BIOMARCADOR` para inspeccionar la serie de puntuaciones robustas de un paciente. Las líneas horizontales son umbrales estadísticos exploratorios, no límites clínicos.

# %%
import matplotlib.pyplot as plt

PACIENTE_EJEMPLO = df_diario["subject#"].iloc[0]
BIOMARCADOR = "Jitter(%)"
UMBRAL_GRAFICO = 3.5

serie = resultados["m2_scores"].loc[
    (resultados["m2_scores"]["subject#"] == PACIENTE_EJEMPLO) &
    (resultados["m2_scores"]["biomarcador"] == BIOMARCADOR)
].sort_values("dia_seguimiento")

plt.figure(figsize=(11, 4))
plt.plot(serie["dia_seguimiento"], serie["z_robusto"], marker="o")
plt.axhline(UMBRAL_GRAFICO, linestyle="--", label=f"Umbral +{UMBRAL_GRAFICO}")
plt.axhline(-UMBRAL_GRAFICO, linestyle="--", label=f"Umbral -{UMBRAL_GRAFICO}")
plt.axhline(0, color="black", linewidth=0.8)
plt.xlabel("Día de seguimiento")
plt.ylabel("Puntuación Z robusta")
plt.title(f"M2: {BIOMARCADOR} — paciente {PACIENTE_EJEMPLO}")
plt.legend()
plt.grid(alpha=0.25)
plt.show()

# %% [markdown]
# ## 22. Visualización opcional: rareza empírica de M3
# 
# La visualización muestra la evolución del índice empírico de rareza para la configuración principal de M3 (tres componentes, semilla 42). Un valor inferior o igual a alpha indica que la observación supera el criterio operativo de rareza respecto a la calibración basal.

# %%
import matplotlib.pyplot as plt

PACIENTE_EJEMPLO = df_diario["subject#"].iloc[0]
serie_m3 = resultados["m3_scores"].loc[
    (resultados["m3_scores"]["subject#"] == PACIENTE_EJEMPLO) &
    (resultados["m3_scores"]["n_componentes"] == 3) &
    (resultados["m3_scores"]["seed"] == 42)
].sort_values("dia_seguimiento")

if "indice_rareza_empirico" in serie_m3.columns and serie_m3["indice_rareza_empirico"].notna().any():
    plt.figure(figsize=(11, 4))
    plt.plot(
        serie_m3["dia_seguimiento"],
        serie_m3["indice_rareza_empirico"],
        marker="o", label="Rareza empírica"
    )
    plt.axhline(ALPHA_COMPARACION, color="red", linestyle="--", label="Alpha = {:.2f}".format(ALPHA_COMPARACION))
    plt.xlabel("Día de seguimiento")
    plt.ylabel("Índice empírico de rareza")
    plt.title("M3: rareza calibrada — paciente {}".format(PACIENTE_EJEMPLO))
    plt.legend()
    plt.grid(alpha=0.25)
    plt.show()
else:
    print("No hay puntuaciones calibradas para este paciente/configuración.")

# %% [markdown]
# ## 23. Consideraciones para interpretar los resultados
# 
# 1. Las puntuaciones de anomalía no equivalen a anomalías clínicas confirmadas.
# 2. Las jornadas registradas no tienen por qué ser días naturales consecutivos. La persistencia se refiere a sesiones consecutivas con medición.
# 3. Todos los modelos principales utilizan un panel común de 14 variables; se excluyen `Jitter:DDP` y `Shimmer:DDA` por redundancia algebraica práctica.
# 4. M3 utiliza normalización individual, una PCA compartida y detectores Isolation Forest independientes por paciente. La PCA reduce la dimensión, pero no aumenta el número de observaciones individuales.
# 5. La calibración utiliza diez puntuaciones OOF por paciente para M2/M3 y 420 puntuaciones OOF para los modelos poblacionales. La resolución mínima individual es 1/11; con alpha=0,10, una alerta requiere superar prácticamente todas las puntuaciones basales. Los índices de rareza son aproximados y discretos, no probabilidades clínicas ni garantías conformales.
# 6. El control M3 global utiliza la misma normalización individual y PCA que M3, pero sustituye los 42 detectores por un único detector global.
# 7. Los parámetros, transformaciones y referencias se ajustan exclusivamente con las observaciones basales; las jornadas de evaluación no intervienen en el entrenamiento ni en la calibración.
# 8. La UPDRS se utiliza únicamente como información complementaria y exploratoria, no como etiqueta de anomalía.
# 

# %% [markdown]
# ## 24. Guardar modelos entrenados, calibración y configuración del experimento
# 
# Esta sección guarda los modelos ajustados y la información necesaria para interpretar y reproducir cada ejecución. Se generan dos archivos dentro de `modelos_tfm/`: un paquete `.joblib` con los estimadores, escaladores, PCA, referencias y resultados de calibración; y un `.json` legible con la configuración, hiperparámetros, variables utilizadas, semillas, método de calibración, alpha, versiones de software y huella de los datos.

# %%
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn

try:
    import statsmodels
    STATSMODELS_VERSION = statsmodels.__version__
except ImportError:
    STATSMODELS_VERSION = None


def _a_json_seguro(obj):
    """Convierte objetos NumPy/Pandas a tipos compatibles con JSON."""
    if obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, dict):
        return {str(k): _a_json_seguro(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_a_json_seguro(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _a_json_seguro(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (str, int)):
        return obj
    return repr(obj)


def _resumen_isolation_forest(modelo):
    """Registra parámetros configurados y atributos aprendidos del IF."""
    return {
        "clase": type(modelo).__name__,
        "parametros_configurados": _a_json_seguro(modelo.get_params(deep=False)),
        "n_features_in": _a_json_seguro(getattr(modelo, "n_features_in_", None)),
        "max_samples_": _a_json_seguro(getattr(modelo, "max_samples_", None)),
        "offset_": _a_json_seguro(getattr(modelo, "offset_", None)),
    }


def _resumen_pca(pca):
    """Registra configuración y resultados principales de una PCA ajustada."""
    return {
        "clase": type(pca).__name__,
        "parametros_configurados": _a_json_seguro(pca.get_params(deep=False)),
        "n_features_in": _a_json_seguro(getattr(pca, "n_features_in_", None)),
        "n_components_": _a_json_seguro(getattr(pca, "n_components_", None)),
        "explained_variance_ratio": _a_json_seguro(
            getattr(pca, "explained_variance_ratio_", None)
        ),
        "varianza_explicada_total": _a_json_seguro(
            np.sum(pca.explained_variance_ratio_)
            if hasattr(pca, "explained_variance_ratio_") else None
        ),
    }


def guardar_modelos_y_configuracion(
    resultados,
    configuracion,
    carpeta="modelos_tfm",
    id_col="subject#",
    time_col="dia_seguimiento",
):
    """Guarda modelos, referencias, hiperparámetros, versiones y partición.

    Devuelve un diccionario con las rutas de los archivos .joblib y .json.
    Requiere que ejecutar_modelos haya finalizado correctamente.
    """
    if "modelos" not in resultados or "datos" not in resultados:
        raise KeyError("resultados no contiene los modelos y datos esperados.")

    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)

    modelos = resultados["modelos"]
    datos = resultados["datos"]
    basal = datos["basal"].copy()
    evaluacion = datos["evaluacion"].copy()
    ordenados = datos["ordenados"].copy()

    # Registrar el conjunto exacto de columnas usado y una huella reproducible.
    variables = list(configuracion["variables_acusticas"])
    columnas_hash = [id_col, time_col] + variables
    if "n_mediciones" in ordenados.columns:
        columnas_hash.append("n_mediciones")
    datos_hash = (
        ordenados[columnas_hash]
        .sort_values([id_col, time_col])
        .reset_index(drop=True)
    )
    hash_datos = hashlib.sha256(
        pd.util.hash_pandas_object(datos_hash, index=False).values.tobytes()
    ).hexdigest()

    # Describir los hiperparámetros reales de cada modelo ajustado.
    resumen_modelos = {}

    if modelos.get("m1_if_raw") is not None:
        resumen_modelos["M1_IF_sin_PCA"] = {
            "tipo": "IsolationForest poblacional sobre variables originales",
            "variables_entrada": variables,
            "n_observaciones_entrenamiento": int(len(basal)),
            "isolation_forest": _resumen_isolation_forest(modelos["m1_if_raw"]),
        }

    m1_pca = modelos.get("m1_if_pca", {})
    if m1_pca:
        resumen_config_pca = {}
        for n_comp, objetos in m1_pca.get("modelos", {}).items():
            resumen_config_pca[str(n_comp)] = {
                "pca": _resumen_pca(objetos["pca"]),
                "isolation_forest": _resumen_isolation_forest(objetos["if"]),
                "n_observaciones_entrenamiento": int(len(basal)),
            }
        resumen_modelos["M1_IF_con_PCA"] = {
            "tipo": "RobustScaler + PCA + IsolationForest poblacional",
            "variables_originales": variables,
            "variables_utilizadas_por_PCA": list(m1_pca.get("variables_pca", [])),
            "robust_scaler": _a_json_seguro(m1_pca["scaler"].get_params(deep=False)),
            "configuraciones_por_componentes": resumen_config_pca,
        }

    m3 = modelos.get("m3_if_pca_individual", {})
    if m3:
        resumen_config_m3 = {}
        for n_comp, objetos in m3.get("por_componentes", {}).items():
            modelos_paciente = objetos.get("modelos_pacientes", {})
            modelos_por_semilla = objetos.get("modelos_por_semilla", {})
            resumen_config_m3[str(n_comp)] = {
                "pca_compartida": _resumen_pca(objetos["pca"]),
                "standard_scaler": _a_json_seguro(objetos["scaler"].get_params(deep=False)),
                "n_detectores_individuales_entrenados": int(len(modelos_paciente)),
                "semillas_evaluadas": [int(s) for s in modelos_por_semilla.keys()],
                "detectores_por_semilla": {
                    str(semilla): {
                        str(paciente): _resumen_isolation_forest(modelo)
                        for paciente, modelo in modelos_semilla.items()
                    }
                    for semilla, modelos_semilla in modelos_por_semilla.items()
                },
                "n_observaciones_basales_por_paciente": int(configuracion["n_basal"]),
                "n_estimators": int(m3.get("n_estimators", configuracion.get("n_estimators_m3", 100))),
            }
        resumen_modelos["M3_PCA_IF_individual"] = {
            "tipo": "Normalización individual + PCA compartida + IsolationForest por paciente",
            "variables_originales": variables,
            "variables_utilizadas": list(m3.get("variables_utilizadas", [])),
            "variables_excluidas": list(m3.get("variables_excluidas", [])),
            "n_estimators": int(m3.get("n_estimators", configuracion.get("n_estimators_m3", 100))),
            "semillas": _a_json_seguro(m3.get("semillas", [])),
            "umbrales_calibrados": _a_json_seguro(
                resultados.get("m3_umbrales", pd.DataFrame()).to_dict(orient="records")
                if isinstance(resultados.get("m3_umbrales"), pd.DataFrame) else []
            ),
            "configuraciones_por_componentes": resumen_config_m3,
        }

    # Control M3: un Isolation Forest global sobre la misma PCA individualizada.
    control_m3 = modelos.get("m3_control_if_global_pca", {})
    if control_m3:
        resumen_modelos["M3_control_IF_global_PCA"] = {
            str(nc): {
                "pca": _resumen_pca(obj["pca"]),
                "scaler": _a_json_seguro(obj["scaler"].get_params(deep=False)),
                "isolation_forest": _resumen_isolation_forest(obj["if"]),
                "variables_utilizadas": list(obj.get("variables_utilizadas", [])),
            }
            for nc, obj in control_m3.items()
        }

    # El modelo estadístico no tiene un estimador sklearn que serializar,
    # pero sus referencias y criterios quedan guardados en el paquete.
    resumen_modelos["M1_estadistico"] = {
        "tipo": "Referencia estadística poblacional",
        "estadisticos": ["media", "desviacion_tipica", "mediana", "MAD", "IQR", "Qn"],
        "referencia": "resultados['m1_ref']",
    }
    resumen_modelos["M2_estadistico_personalizado"] = {
        "tipo": "Referencia estadística individual por paciente y biomarcador",
        "jerarquia_escala": ["MAD", "IQR", "Qn", "escala_intraindividual_compartida_LOO", "no_evaluable"],
        "referencia": "resultados['m2_refs']",
    }

    # Resumen de datos y trazabilidad de la partición temporal.
    jornadas = ordenados.groupby(id_col)[time_col].nunique()
    configuracion_completa = _a_json_seguro(configuracion.copy())
    metadata = {
        "formato": "TFM_Parkinson_modelos_y_configuracion",
        "version_formato": 1,
        "fecha_guardado_utc": datetime.now(timezone.utc).isoformat(),
        "configuracion_experimento": configuracion_completa,
        "datos": {
            "unidad_analisis": "paciente-dia",
            "n_pacientes": int(ordenados[id_col].nunique()),
            "n_observaciones_totales": int(len(ordenados)),
            "n_observaciones_basales": int(len(basal)),
            "n_observaciones_evaluacion": int(len(evaluacion)),
            "min_jornadas_por_paciente": int(jornadas.min()),
            "mediana_jornadas_por_paciente": float(jornadas.median()),
            "max_jornadas_por_paciente": int(jornadas.max()),
            "columnas_hash": columnas_hash,
            "sha256_datos_ordenados": hash_datos,
        },
        "hiperparametros_y_modelos_ajustados": resumen_modelos,
        "versiones_software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "statsmodels": STATSMODELS_VERSION,
            "joblib": joblib.__version__,
        },
        "notas": [
            "Las puntuaciones de anomalía no son etiquetas clínicas.",
            "La PCA y los escaladores se ajustan solo con datos basales.",
            "Los detectores M3 se entrenan con las observaciones basales de cada paciente.",
            "La huella SHA-256 permite comprobar si se está utilizando el mismo conjunto de datos y orden de columnas.",
        ],
    }

    # Guardar también qué jornadas exactas pertenecieron a cada partición.
    columnas_particion = [id_col, time_col]
    if "n_mediciones" in basal.columns:
        columnas_particion.append("n_mediciones")
    particion = {
        "columnas": columnas_particion,
        "basal": basal[columnas_particion].to_dict(orient="records"),
        "evaluacion": evaluacion[columnas_particion].to_dict(orient="records"),
    }

    paquete = {
        "formato": "TFM_Parkinson_model_bundle",
        "version_formato": 1,
        "metadata": metadata,
        "modelos": modelos,
        "referencias": {
            "M1_estadistico_poblacional": resultados.get("m1_ref"),
            "M2_estadistico_individual": resultados.get("m2_refs"),
            "M3_normalizacion_individual": resultados.get("m3_refs"),
        },
        "diagnosticos_M3": {
            "umbrales": resultados.get("m3_umbrales"),
            "estabilidad": resultados.get("m3_estabilidad"),
            "sensibilidad_basal": resultados.get("m3_sensibilidad_resumen"),
        },
        "calibracion_comparable": resultados.get("calibracion_comparable", {}),
        "resultados_calibrados": resultados.get("resultados_calibrados", pd.DataFrame()),
        "m3_control_scores": resultados.get("m3_control_scores", pd.DataFrame()),
        "particion_temporal": particion,
        "columnas": {
            "id_col": id_col,
            "time_col": time_col,
            "variables_acusticas": variables,
        },
    }

    marca_tiempo = datetime.now().strftime("%Y%m%d_%H%M%S")
    nombre_base = f"Modelos_TFM_Parkinson_{marca_tiempo}"
    ruta_joblib = carpeta / f"{nombre_base}.joblib"
    ruta_json = carpeta / f"{nombre_base}_configuracion.json"

    joblib.dump(paquete, ruta_joblib, compress=3)
    with open(ruta_json, "w", encoding="utf-8") as archivo:
        json.dump(metadata, archivo, ensure_ascii=False, indent=2, allow_nan=False)

    return {
        "ruta_joblib": str(ruta_joblib.resolve()),
        "ruta_json": str(ruta_json.resolve()),
    }


# Configuración explícita de esta ejecución. Se guarda junto a los objetos ajustados.
configuracion_entrenamiento = {
    "n_basal": N_BASAL,
    "variables_acusticas": list(variables_acusticas),
    "n_componentes": list(N_COMPONENTES),
    "umbrales_estadisticos": list(UMBRALES),
    "n_estimators_isolation_forest": N_ESTIMATORS,
    "n_estimators_m3": N_ESTIMATORS_M3,
    "semillas_m3": list(SEMILLAS_M3),
    "variables_m3_excluidas_por_redundancia": M3_VARIABLES_EXCLUIDAS_REDUNDANCIA,
    "variables_m3_utilizadas": resultados["modelos"]["m3_if_pca_individual"]["variables_utilizadas"],
    "calibracion_comparable": "10-fold leave-one-baseline-session-out; M1 calibración global OOF (420 scores), M2 y M3 calibración individual (10 scores por paciente)",
    "alpha_operativo": ALPHA_COMPARACION,
    "panel_comun": list(PANEL_COMUN),
    "variables_excluidas_por_redundancia": list(VARIABLES_EXCLUIDAS_REDUNDANCIA),
    "calibracion_m3_semillas_por_componentes": {str(k): list(v) for k, v in SEMILLAS_M3_CALIBRACION.items()},
    "random_state": RANDOM_STATE,
    "id_col": "subject#",
    "time_col": "dia_seguimiento",
    "unidad_analisis": "paciente-dia",
    "modelos_incluidos": [
        "M1_estadistico_poblacional",
        "M1_IF_sin_PCA",
        "M1_IF_con_PCA",
        "M2_estadistico_personalizado",
        "M3_PCA_IF_individual",
        "M3_control_IF_global_PCA",
    ],
}

archivos_modelos_guardados = guardar_modelos_y_configuracion(
    resultados=resultados,
    configuracion=configuracion_entrenamiento,
    carpeta="modelos_tfm",
    id_col="subject#",
    time_col="dia_seguimiento",
)

print("Modelos y configuración guardados:")
print("Archivo de modelos:", archivos_modelos_guardados["ruta_joblib"])
print("Archivo de configuración:", archivos_modelos_guardados["ruta_json"])


# %% [markdown]
# ## 25. Recuperar modelos guardados en otra sesión
# 
# Para volver a utilizar los modelos en una sesión posterior, carga el archivo `.joblib` generado en la sección anterior. El paquete incluye los estimadores, referencias, PCA, escaladores y tablas de calibración. El JSON permite consultar la configuración sin cargar los objetos de Python.
# 
# > Por seguridad, carga únicamente archivos `.joblib` que tú mismo hayas generado o cuya procedencia sea de confianza: la deserialización de objetos Python puede ejecutar código.

# %%
# Si la sesión actual sigue abierta, utiliza la ruta que acaba de devolver la función.
# Si has reiniciado el kernel, sustituye la ruta por la de tu archivo .joblib.

RUTA_PAQUETE_MODELOS = archivos_modelos_guardados["ruta_joblib"]
paquete_modelos = joblib.load(RUTA_PAQUETE_MODELOS)

modelos_guardados = paquete_modelos["modelos"]
referencias_guardadas = paquete_modelos["referencias"]
configuracion_guardada = paquete_modelos["metadata"]

print("Paquete recuperado correctamente.")
print("Fecha de guardado:", configuracion_guardada["fecha_guardado_utc"])
print("Configuración:")
display(pd.DataFrame([
    {"parámetro": k, "valor": v}
    for k, v in configuracion_guardada["configuracion_experimento"].items()
]))

# Ejemplos de acceso a objetos guardados:
modelo_m1_if = modelos_guardados["m1_if_raw"]
# PCA poblacional con 3 componentes:
modelo_m1_pca_3 = modelos_guardados["m1_if_pca"]["modelos"][3]
# PCA compartida y detectores M3 con 3 componentes:
modelo_m3_3 = modelos_guardados["m3_if_pca_individual"]["por_componentes"][3]


# Calibración comparable y puntuaciones calibradas guardadas
calibracion_guardada = paquete_modelos.get("calibracion_comparable", {})
resultados_calibrados_guardados = paquete_modelos.get("resultados_calibrados")
modelo_control_m3 = modelos_guardados.get("m3_control_if_global_pca", {})
print("Calibración comparable recuperada:", bool(calibracion_guardada))
print("Variantes de control M3:", list(modelo_control_m3.keys()))



