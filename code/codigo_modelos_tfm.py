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

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

try:
    from statsmodels.robust.scale import qn_scale as _statsmodels_qn_scale
except ImportError:  # Se ofrece una alternativa para no detener el programa.
    _statsmodels_qn_scale = None


# -----------------------------------------------------------------------------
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


def estimar_escala_individual(x: Iterable[float]) -> Dict[str, float | str]:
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
    escalas: Dict[Tuple[object, str], Dict[str, float | str]] = {}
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
        n_jobs=-1,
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
# 6. M3: PCA compartida sobre datos normalizados individualmente + 42 IF
# -----------------------------------------------------------------------------

def ejecutar_if_personalizado_pca(
    basal: pd.DataFrame,
    evaluacion: pd.DataFrame,
    referencias_individuales: pd.DataFrame,
    variables: Sequence[str],
    id_col: str,
    time_col: str,
    n_componentes: Sequence[int] = (2, 3, 4),
    n_estimators: int = 200,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """M3: normalización robusta individual, PCA compartida e IF por paciente."""
    # Normalización con referencias basales individuales y escala fallback LOO.
    basal_norm, variables_validas, variables_excluidas = normalizar_individualmente(
        basal, referencias_individuales, variables, id_col
    )
    eval_norm, _, _ = normalizar_individualmente(
        evaluacion, referencias_individuales, variables, id_col
    )

    Xb = basal_norm[variables_validas].to_numpy(dtype=float)
    Xe = eval_norm[variables_validas].to_numpy(dtype=float)

    scores_total = []
    varianza_total = []
    modelos = {
        "variables_utilizadas": variables_validas,
        "variables_excluidas": variables_excluidas,
        "por_componentes": {},
    }

    pacientes = list(basal[id_col].drop_duplicates())

    for n_comp in n_componentes:
        if n_comp > min(Xb.shape[0], Xb.shape[1]):
            warnings.warn(f"Se omite M3 con {n_comp} componentes: dimensión no válida.")
            continue

        # Una PCA compartida, ajustada solo con las 420 observaciones basales.
        pca = PCA(n_components=n_comp, svd_solver="full")
        Tb = pca.fit_transform(Xb)
        Te = pca.transform(Xe)

        scores_pacientes = []
        modelos_pacientes = {}

        for paciente in pacientes:
            idx_b = basal[id_col].to_numpy() == paciente
            idx_e = evaluacion[id_col].to_numpy() == paciente
            X_train_p = Tb[idx_b]
            X_eval_p = Te[idx_e]

            if len(X_train_p) < 5:
                warnings.warn(f"Paciente {paciente}: muy pocas observaciones basales; se omite.")
                continue

            modelo = crear_if(
                n_estimators=n_estimators,
                random_state=random_state,
            )
            modelo.fit(X_train_p)

            ids_p = evaluacion.loc[idx_e, [id_col, time_col] + (["n_mediciones"] if "n_mediciones" in evaluacion.columns else [])]
            scores_p = puntuar_if(
                modelo,
                X_eval_p,
                ids_p,
                id_col,
                time_col,
                "M3_IF_individual_PCA",
                {
                    "n_componentes": n_comp,
                    "n_variables_entrada": len(variables_validas),
                    "n_observaciones_entrenamiento": len(X_train_p),
                },
            )
            scores_pacientes.append(scores_p)
            modelos_pacientes[paciente] = modelo

        if scores_pacientes:
            scores_total.append(pd.concat(scores_pacientes, ignore_index=True))

        modelos["por_componentes"][n_comp] = {
            "pca": pca,
            "modelos_pacientes": modelos_pacientes,
        }
        varianza_total.append({
            "modelo": "M3_PCA_personalizada",
            "n_componentes": n_comp,
            "varianza_explicada_total": float(np.sum(pca.explained_variance_ratio_)),
            "varianza_por_componente": list(pca.explained_variance_ratio_),
            "variables_utilizadas": ", ".join(variables_validas),
        })

    scores_df = pd.concat(scores_total, ignore_index=True) if scores_total else pd.DataFrame()
    varianza_df = pd.DataFrame(varianza_total)
    return scores_df, varianza_df, referencias_individuales, modelos


# -----------------------------------------------------------------------------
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


def exportar_resultados_excel(resultados: dict, ruta: str = "Resultados_modelos_TFM.xlsx") -> str:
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
        "Escalas_no_estimables": resultados.get("diagnostico_escalas"),
    }
    with pd.ExcelWriter(ruta, engine="openpyxl") as writer:
        for nombre, tabla in hojas.items():
            if isinstance(tabla, pd.DataFrame):
                tabla.to_excel(writer, sheet_name=nombre[:31], index=False)
    return ruta


# -----------------------------------------------------------------------------
# 8. Función principal
# -----------------------------------------------------------------------------

def ejecutar_modelos(
    df_diario: pd.DataFrame,
    variables_acusticas: Sequence[str],
    n_basal: int = 10,
    n_componentes: Sequence[int] = (2, 3, 4),
    umbrales: Sequence[float] = (2.0, 2.5, 3.0, 3.5),
    n_estimators: int = 200,
    random_state: int = 42,
    id_col: str = "subject#",
    time_col: str = "dia_seguimiento",
    exportar_excel: bool = True,
    ruta_excel: str = "Resultados_modelos_TFM.xlsx",
) -> dict:
    """Ejecuta M1 estadístico, M1 IF (con/sin PCA), M2 y M3.

    Devuelve un diccionario con tablas, modelos ajustados y diagnósticos.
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

    # M1a: estadístico poblacional.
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

    # M3: normalización individual + PCA compartida + IF individual.
    m3_scores, m3_pca_varianza, m3_refs, modelos_m3 = ejecutar_if_personalizado_pca(
        basal, evaluacion, m2_refs, variables, id_col, time_col,
        n_componentes, n_estimators, random_state,
    )

    # Diagnóstico de variables/escala no estimable en M2.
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
        "m3_refs": m3_refs,
        "m3_scores": m3_scores,
        "m3_pca_varianza": m3_pca_varianza,
        "diagnostico_escalas": diagnostico_escalas,
        "modelos": {
            "m1_if_raw": modelo_m1_if_raw,
            "m1_if_pca": modelos_m1_if_pca,
            "m3_if_pca_individual": modelos_m3,
        },
        "datos": {"ordenados": datos, "basal": basal, "evaluacion": evaluacion},
    }

    if exportar_excel:
        resultados["archivo_excel"] = exportar_resultados_excel(resultados, ruta_excel)

    return resultados


if __name__ == "__main__":
    print(
        "Este módulo se importa desde el notebook. Ejemplo:\n"
        "from codigo_modelos_tfm import ejecutar_modelos\n"
        "resultados = ejecutar_modelos(df_diario, variables_acusticas)"
    )
