# %%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# %% [markdown]
# Importación del dataframe

# %%
df = pd.read_csv("parkinsons_updrs.data")

# %% [markdown]
# Comprobación de la estructura del dataframe

# %%
print(df.shape)

# %% [markdown]
# Comprobación de valores vacíos

# %%
# Número de valores ausentes por variable
valores_ausentes = df.isnull().sum()

# Porcentaje de valores ausentes por variable
porcentaje_ausentes = (df.isnull().mean() * 100).round(2)

resultado = pd.DataFrame({
    "Valores ausentes": valores_ausentes,
    "Porcentaje (%)": porcentaje_ausentes
})

print(resultado)

# %% [markdown]
# Comprobación de duplicados

# %%
duplicados_completos = df.duplicated().sum()

print("Registros duplicados completos:", duplicados_completos)

# %% [markdown]
# Comprobación de duplicados según paciente y tiempo

# %%
duplicados_temporales = df.duplicated(
    subset=["subject#", "test_time"],
    keep=False
)

print(
    "Registros con mismo paciente y tiempo:",
    duplicados_temporales.sum()
)

# %%
duplicados_temporales = df.duplicated(
    subset=["subject#", "test_time"],
    keep="first"
)

print(
    "Registros con mismo paciente y tiempo:",
    duplicados_temporales.sum()
)

# %% [markdown]
# Comprobación de tipos de datos

# %%
print(df.dtypes)

# %% [markdown]
# Comprobación de los valores de la variable sex

# %%
print(df["sex"].value_counts(dropna=False))

# %%
df_float = df.select_dtypes(include=['float64'])

df_float = df_float.drop(columns="test_time")

# Crear diagrama de cajas
df_float.boxplot(figsize=(12, 6))

plt.title("Diagrama de cajas de las variables Float")
plt.ylabel("Valores")
plt.xticks(rotation=45)
plt.grid(True)

plt.show()

# %%
df_select = df[["motor_UPDRS", "total_UPDRS", "HNR"]]

df_select.boxplot(figsize=(12, 6))

plt.title("Diagrama de cajas de las variables motor, total y HNR")
plt.ylabel("Valores")
plt.xticks(rotation=45)
plt.grid(True)

plt.show()

# %%
df_float = df.select_dtypes(include=['float64'])

df_float = df_float.drop(columns="test_time")
df_float = df_float.drop(columns="motor_UPDRS")
df_float = df_float.drop(columns="total_UPDRS")
df_float = df_float.drop(columns="HNR")
# Crear diagrama de cajas
df_float.boxplot(figsize=(12, 6))

plt.title("Diagrama de cajas")
plt.ylabel("Valores")
plt.xticks(rotation=45)
plt.grid(True)

plt.show()

# %% [markdown]
# Comprobaciones de coherencia longitudinal

# %%
# Número de registros por paciente
registros_por_paciente = df.groupby("subject#").size()

print(registros_por_paciente.describe())

# Comprobar si la edad cambia dentro de cada paciente
edad_por_paciente = df.groupby("subject#")["age"].nunique()

print("Pacientes con varias edades registradas:",
      (edad_por_paciente > 1).sum())

# Comprobar si el sexo cambia dentro de cada paciente
sexo_por_paciente = df.groupby("subject#")["sex"].nunique()

print("Pacientes con varios valores de sexo:",
      (sexo_por_paciente > 1).sum())

# Tiempo inicial y final por paciente
seguimiento = df.groupby("subject#")["test_time"].agg(
    ["min", "max", "count"]
)

print(seguimiento)

# %% [markdown]
# Ordeno el dataframe por subject# y test_time

# %%
df_mod = df.sort_values(by=['subject#', 'test_time'])

# %% [markdown]
# Creo las categorías de varaibles según su función

# %%
variables_identificacion = [
    "subject#"
]

variables_demograficas = [
    "age",
    "sex"
]

variables_temporales = [
    "test_time"
]

variables_clinicas = [
    "motor_UPDRS",
    "total_UPDRS"
]

variables_acusticas = [
    "Jitter(%)",
    "Jitter(Abs)",
    "Jitter:RAP",
    "Jitter:PPQ5",
    "Jitter:DDP",
    "Shimmer",
    "Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "Shimmer:APQ11",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "PPE"
]


# Información de identificación, demografía y tiempo
df_contexto = df_mod[
    variables_identificacion
    + variables_demograficas
    + variables_temporales
].copy()

# Biomarcadores acústicos junto con sus referencias
df_voz = df_mod[
    variables_identificacion
    + variables_temporales
    + variables_acusticas
].copy()

# Información clínica separada
df_clinico = df_mod[
    variables_identificacion
    + variables_temporales
    + variables_clinicas
].copy()

# --------------------------------------------------
# 7. Comprobar la organización final
# --------------------------------------------------

print("Dimensiones del conjunto original:", df_mod.shape)
print("Dimensiones del conjunto organizado:", df_mod.shape)

print("Pacientes:", df_mod["subject#"].nunique())
print("Registros:", len(df_mod))

print("\nPrimeros registros ordenados:")
print(df_mod.head())

print("\nDimensiones de las vistas:")
print("Contexto:", df_contexto.shape)
print("Biomarcadores vocales:", df_voz.shape)
print("Información clínica:", df_clinico.shape)


# %% [markdown]
# Guardo el conjunto de datos depués de finalizar el apartado de recolección y preparación de datos

# %%
df_mod.to_csv("df_preparado.csv")

# %% [markdown]
# EDA

# %%
n_registros = len(df_mod)
n_pacientes = df_mod["subject#"].nunique()
n_variables = df_mod.shape[1]

print("CARACTERÍSTICAS GENERALES")
print("-------------------------")
print("Número de registros:", n_registros)
print("Número de pacientes:", n_pacientes)
print("Número de variables:", n_variables)

# %% [markdown]
# Creación de tabla con un registro por paciente

# %%
df_pacientes = (
    df_mod
    .groupby("subject#")
    .agg(
        age=("age", "first"),
        sex=("sex", "first"),
        n_registros=("test_time", "count"),
        tiempo_inicial=("test_time", "min"),
        tiempo_final=("test_time", "max")
    )
)

df_pacientes["duracion_seguimiento"] = (
    df_pacientes["tiempo_final"]
    - df_pacientes["tiempo_inicial"]
)

# %% [markdown]
# Características demográficas

# %%
print("\nEdad:")
print(df_pacientes["age"].describe())

print("\nSexo:")
sexo = (
    df_pacientes["sex"]
    .map({0: "Hombre", 1: "Mujer"})
    .value_counts()
    .reindex(["Hombre", "Mujer"], fill_value=0)
)

print(sexo)

print("\nPorcentaje por sexo:")
print((sexo / n_pacientes * 100).round(2))

# %% [markdown]
# Número de registros por paciente

# %%
print(df_pacientes["n_registros"].describe())

print("\nPacientes ordenados por número de registros:")
print(df_pacientes["n_registros"].sort_values())

# %%

import pandas as pd
import numpy as np

# Crear una copia para conservar los datos originales
df_agregate = df_mod.copy()

# Eliminar una posible columna de índice exportada desde CSV
df_agregate = df_agregate.loc[
    :,
    ~df_agregate.columns.astype(str).str.match(r"^Unnamed:|^$")
]

# Obtener la parte entera de test_time
df_agregate["dia_seguimiento"] = np.floor(
    df_agregate["test_time"]
).astype(int)

# Comprobar que edad y sexo son constantes por paciente
inconsistencias = df_agregate.groupby("subject#").agg(
    edades=("age", "nunique"),
    sexos=("sex", "nunique")
)

if ((inconsistencias["edades"] > 1) |
    (inconsistencias["sexos"] > 1)).any():
    raise ValueError(
        "Hay pacientes con diferentes edades o sexos registrados."
    )

# Definir las variables que se promediarán
variables_media = [
    "test_time",
    "motor_UPDRS",
    "total_UPDRS",
    "Jitter(%)",
    "Jitter(Abs)",
    "Jitter:RAP",
    "Jitter:PPQ5",
    "Jitter:DDP",
    "Shimmer",
    "Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "Shimmer:APQ11",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "PPE"
]

# Definir las operaciones de agrupación
agregaciones = {
    columna: "mean"
    for columna in variables_media
}

# Mantener las variables demográficas originales
agregaciones.update({
    "age": "first",
    "sex": "first"
})

# Agrupar por paciente y día de seguimiento
df_diario = (
    df_agregate.groupby(
        ["subject#", "dia_seguimiento"],
        as_index=False
    )
    .agg(agregaciones)
)

# Calcular cuántas grabaciones se han agrupado
conteo = (
    df_agregate.groupby(["subject#", "dia_seguimiento"])
    .size()
    .reset_index(name="n_mediciones")
)

# Incorporar el número de grabaciones agrupadas
df_diario = df_diario.merge(
    conteo,
    on=["subject#", "dia_seguimiento"],
    how="left"
)

# Ordenar el resultado
df_diario = df_diario.sort_values(
    ["subject#", "dia_seguimiento"]
).reset_index(drop=True)

print(df_diario.head())
print("Dimensiones originales:", df_agregate.shape)
print("Dimensiones agrupadas:", df_diario.shape)

# Número de registros por paciente después de agrupar
registros_por_paciente = (
    df_diario.groupby("subject#")
    .size()
    .reset_index(name="n_registros")
)

df_diario.to_csv("df_diario.csv", index=False)

print(registros_por_paciente.to_string(index=False))
print(registros_por_paciente["n_registros"].describe())


# %% [markdown]
# Extensión temporal del seguimiento

# %%
print(df_pacientes["duracion_seguimiento"].describe())

print("\nSeguimiento por paciente:")
print(
    df_pacientes[
        ["tiempo_inicial", "tiempo_final",
         "duracion_seguimiento", "n_registros"]
    ]
)

# %% [markdown]
# Gráficas

# %% [markdown]
# Distribución de edades

# %%
plt.figure(figsize=(8, 5))
plt.hist(df_pacientes["age"], bins=10, edgecolor="black")
plt.xlabel("Edad (años)")
plt.ylabel("Número de pacientes")
plt.title("Distribución de edades de los participantes")
plt.grid(axis="y", alpha=0.3)
plt.show()

# %% [markdown]
# Distribución por sexo

# %%
plt.figure(figsize=(6, 5))
sexo.plot(kind="bar", edgecolor="black")
plt.xlabel("Sexo")
plt.ylabel("Número de pacientes")
plt.title("Distribución de participantes por sexo")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.show()

# %% [markdown]
# Número de registros por paciente

# %%
plt.figure(figsize=(12, 5))
df_pacientes["n_registros"].sort_index().plot(
    kind="bar",
    edgecolor="black"
)
plt.xlabel("Identificador del paciente")
plt.ylabel("Número de registros")
plt.title("Número de grabaciones vocales por paciente")
plt.grid(axis="y", alpha=0.3)
plt.show()

# %%
plt.figure(figsize=(12, 5))
registros_por_paciente["n_registros"].sort_index().plot(
    kind="bar",
    edgecolor="black"
)
plt.xlabel("Identificador del paciente")
plt.ylabel("Número de registros")
plt.title("Número de registros por paciente")
plt.grid(axis="y", alpha=0.3)
plt.show()

# %% [markdown]
# Duración del seguimiento por paciente

# %%
plt.figure(figsize=(12, 5))
df_pacientes["duracion_seguimiento"].sort_index().plot(
    kind="bar",
    edgecolor="black"
)
plt.xlabel("Identificador del paciente")
plt.ylabel("Duración (días)")
plt.title("Duración del seguimiento por paciente")
plt.grid(axis="y", alpha=0.3)
plt.show()

# %%


# Seleccionar los 16 biomarcadores acústicos
df_biomarcadores = df_mod[variables_acusticas].copy()

# Verificar que las variables son numéricas
df_biomarcadores = df_biomarcadores.apply(
    pd.to_numeric,
    errors="coerce"
)

# Estadísticos descriptivos
estadisticos = df_biomarcadores.describe().T

# Añadir rango intercuartílico y asimetría
estadisticos["IQR"] = (
    estadisticos["75%"] - estadisticos["25%"]
)

estadisticos["Asimetría"] = df_biomarcadores.skew()

# Seleccionar y ordenar las columnas
estadisticos = estadisticos[
    [
        "count",
        "mean",
        "50%",
        "std",
        "min",
        "25%",
        "75%",
        "max",
        "IQR",
        "Asimetría"
    ]
]

# Cambiar nombres para presentar la tabla
estadisticos = estadisticos.rename(
    columns={
        "count": "N",
        "mean": "Media",
        "50%": "Mediana",
        "std": "Desv. típica",
        "min": "Mínimo",
        "25%": "Q1",
        "75%": "Q3",
        "max": "Máximo"
    }
)

print(estadisticos.round(5))


# %%
nombre_excel = "estadisticos_biomarcadores.xlsx"

if not os.path.exists(nombre_excel):
    estadisticos.to_excel(
        "estadisticos_biomarcadores.xlsx"
    )

# %%
def detectar_outliers(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))]
    return len(outliers)

out = detectar_outliers(df, 'Jitter(%)')
print("Outliers en Jitter:", out)
print("Outliers % en Jitter: ", (out/df.shape[0])*100)


# %% [markdown]
# Histograma individual

# %%

import math

n_variables = len(variables_acusticas)

n_filas = 4
n_columnas = 4

fig, axes = plt.subplots(
    n_filas,
    n_columnas,
    figsize=(16, 13)
)

axes = axes.flatten()

for i, variable in enumerate(variables_acusticas):

    datos = df_biomarcadores[variable].dropna()

    axes[i].hist(
        datos,
        bins=30,
        edgecolor="black"
    )

    axes[i].set_title(variable)
    axes[i].set_xlabel("Valor")
    axes[i].set_ylabel("Frecuencia")

    axes[i].grid(
        axis="y",
        alpha=0.3
    )

# Ajustar distribución de los gráficos
plt.suptitle(
    "Distribución de los biomarcadores acústicos",
    fontsize=15
)

plt.tight_layout()
plt.show()


# %% [markdown]
# Diagrama de caja individual

# %%
fig, axes = plt.subplots(
    4,
    4,
    figsize=(16, 13)
)

axes = axes.flatten()

for i, variable in enumerate(variables_acusticas):

    datos = df_biomarcadores[variable].dropna()

    axes[i].boxplot(
        datos,
        vert=True
    )

    axes[i].set_title(variable)
    axes[i].set_ylabel("Valor")
    axes[i].set_xticks([])

    axes[i].grid(
        axis="y",
        alpha=0.3
    )

plt.suptitle(
    "Diagramas de caja de los biomarcadores acústicos",
    fontsize=15
)

plt.tight_layout()
plt.show()


# %% [markdown]
# Variabilidad Interindividual

# %%
medias_paciente = (
    df_diario
    .groupby("subject#")[variables_acusticas]
    .mean()
)

variabilidad_inter = medias_paciente.agg(
    ["mean", "median", "std", "min", "max"]
).T

variabilidad_inter.columns = [
    "Media", "Mediana", "Desv. típica", "Mínimo", "Máximo"
]

print(variabilidad_inter.round(6))

# %% [markdown]
# Distribución de medias individuales

# %%
fig, axes = plt.subplots(4, 4, figsize=(18, 15))

for variable, ax in zip(variables_acusticas, axes.flatten()):
    ax.boxplot(medias_paciente[variable].dropna())
    ax.set_title(variable)
    ax.set_ylabel("Media por paciente")
    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# Variabilidad Intraindividual

# %%

from pathlib import Path
df_analisis = df_diario.copy()

variables_acusticas = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5",
    "Jitter:DDP", "Shimmer", "Shimmer(dB)", "Shimmer:APQ3",
    "Shimmer:APQ5", "Shimmer:APQ11", "Shimmer:DDA",
    "NHR", "HNR", "RPDE", "DFA", "PPE"
]

# Comprobar columnas necesarias
columnas_faltantes = [
    v for v in variables_acusticas
    if v not in df_analisis.columns
]

if "subject#" not in df_analisis.columns:
    raise ValueError("No existe la columna 'subject#'.")

if columnas_faltantes:
    raise ValueError(
        f"Faltan estas variables: {columnas_faltantes}"
    )

# Trabajar únicamente con identificador y biomarcadores
datos = df_analisis[
    ["subject#"] + variables_acusticas
].copy()

# Asegurar formato numérico
datos[variables_acusticas] = (
    datos[variables_acusticas]
    .apply(pd.to_numeric, errors="coerce")
    .replace([np.inf, -np.inf], np.nan)
)

# ============================================================
# 2. AGRUPACIÓN POR PACIENTE
# ============================================================

grupo = datos.groupby("subject#")

# Número de días disponibles para cada paciente y variable
n_observaciones = grupo[variables_acusticas].count()

# Media de cada biomarcador por paciente
medias_paciente = grupo[variables_acusticas].mean()

# Varianza de cada biomarcador por paciente
varianzas_paciente = grupo[variables_acusticas].var(ddof=1)

# Desviación típica de cada biomarcador por paciente
desv_paciente = grupo[variables_acusticas].std(ddof=1)

# ============================================================
# 3. VARIABILIDAD INTERINDIVIDUAL
# ============================================================

# Estadísticos calculados sobre las medias de los pacientes
tabla_inter = pd.DataFrame({
    "Media": medias_paciente.mean(),
    "Mediana": medias_paciente.median(),
    "Desv_tipica": medias_paciente.std(ddof=1),
    "Varianza": medias_paciente.var(ddof=1),
    "Minimo": medias_paciente.min(),
    "Q1": medias_paciente.quantile(0.25),
    "Q3": medias_paciente.quantile(0.75),
    "Maximo": medias_paciente.max()
})

tabla_inter["IQR"] = (
    tabla_inter["Q3"] - tabla_inter["Q1"]
)

tabla_inter["CV_porcentaje"] = (
    tabla_inter["Desv_tipica"]
    / tabla_inter["Media"].abs()
    * 100
)

# Número de pacientes que aportan una media válida
tabla_inter["N_pacientes"] = medias_paciente.count()

# ============================================================
# 4. VARIABILIDAD INTRAINDIVIDUAL
# ============================================================

# Resumen de las varianzas individuales
tabla_intra = pd.DataFrame({
    "Media_varianzas_individuales": (
        varianzas_paciente.mean()
    ),
    "Mediana_varianzas_individuales": (
        varianzas_paciente.median()
    ),
    "Desv_varianzas_entre_pacientes": (
        varianzas_paciente.std(ddof=1)
    ),
    "Min_varianza_individual": (
        varianzas_paciente.min()
    ),
    "Q1_varianza_individual": (
        varianzas_paciente.quantile(0.25)
    ),
    "Q3_varianza_individual": (
        varianzas_paciente.quantile(0.75)
    ),
    "Max_varianza_individual": (
        varianzas_paciente.max()
    ),

    # También conservamos las desviaciones típicas
    "Media_desv_individuales": (
        desv_paciente.mean()
    ),
    "Mediana_desv_individuales": (
        desv_paciente.median()
    ),
    "Desv_desv_entre_pacientes": (
        desv_paciente.std(ddof=1)
    ),
    "Min_desv_individual": (
        desv_paciente.min()
    ),
    "Max_desv_individual": (
        desv_paciente.max()
    )
})

tabla_intra["CV_desv_individuales_porcentaje"] = (
    tabla_intra["Desv_desv_entre_pacientes"]
    / tabla_intra["Media_desv_individuales"]
    * 100
)

tabla_intra["N_pacientes"] = varianzas_paciente.count()

# ============================================================
# 5. VARIANZA INTRAINDIVIDUAL AGRUPADA
# ============================================================

# Grados de libertad de cada paciente
grados_libertad = (n_observaciones - 1).clip(lower=0)

# Suma de cuadrados dentro de cada paciente
suma_cuadrados_intra = (
    varianzas_paciente.fillna(0) * grados_libertad
).sum()

# Total de grados de libertad
total_grados_libertad = grados_libertad.sum()

# Varianza intraindividual agrupada
var_intra_agrupada = (
    suma_cuadrados_intra
    / total_grados_libertad.replace(0, np.nan)
)

# ============================================================
# 6. COMPARACIÓN INTERINDIVIDUAL / INTRAINDIVIDUAL
# ============================================================

var_interindividual = tabla_inter["Varianza"]

# Media de varianzas individuales: todos los pacientes
# tienen el mismo peso
var_intra_media = (
    tabla_intra["Media_varianzas_individuales"]
)

tabla_comparacion = pd.DataFrame({
    "Varianza_interindividual": var_interindividual,
    "Varianza_intra_media": var_intra_media,
    "Varianza_intra_agrupada": var_intra_agrupada,

    "Desv_tipica_interindividual": (
        tabla_inter["Desv_tipica"]
    ),

    "Media_desv_tipicas_intraindividuales": (
        tabla_intra["Media_desv_individuales"]
    ),

    "Desv_tipica_intra_agrupada": (
        np.sqrt(var_intra_agrupada)
    )
})

# Relación entre varianzas
tabla_comparacion["Relacion_inter_intra_media"] = (
    tabla_comparacion["Varianza_interindividual"]
    / tabla_comparacion["Varianza_intra_media"]
)

tabla_comparacion["Relacion_inter_intra_agrupada"] = (
    tabla_comparacion["Varianza_interindividual"]
    / tabla_comparacion["Varianza_intra_agrupada"]
)

# ============================================================
# 7. RESULTADOS INDIVIDUALES
# ============================================================

# Tabla de medias por paciente
tabla_medias_paciente = medias_paciente.copy()
tabla_medias_paciente.index.name = "Paciente"

# Tabla de varianzas por paciente
tabla_varianzas_paciente = varianzas_paciente.copy()
tabla_varianzas_paciente.index.name = "Paciente"

# Tabla de desviaciones típicas por paciente
tabla_desv_paciente = desv_paciente.copy()
tabla_desv_paciente.index.name = "Paciente"

# Número de observaciones diarias por paciente
tabla_conteo = (
    datos.groupby("subject#")
    .size()
    .reset_index(name="Numero_dias")
)

# ============================================================
# 8. MOSTRAR RESULTADOS
# ============================================================

print("\nVARIABILIDAD INTERINDIVIDUAL")
print(tabla_inter.round(8))

print("\nVARIABILIDAD INTRAINDIVIDUAL")
print(tabla_intra.round(8))

print("\nCOMPARACIÓN DE VARIANZAS")
print(tabla_comparacion.round(8))

# ============================================================
# 9. EXPORTACIÓN A EXCEL
# ============================================================

nombre_excel = "Analisis_variabilidad_TFM.xlsx"
if not Path(nombre_excel).exists():
    with pd.ExcelWriter(nombre_excel, engine="openpyxl") as writer:

        tabla_inter.rename_axis(
            "Biomarcador"
        ).to_excel(
            writer,
            sheet_name="Interindividual"
        )

        tabla_intra.rename_axis(
            "Biomarcador"
        ).to_excel(
            writer,
            sheet_name="Intraindividual"
        )

        tabla_comparacion.rename_axis(
            "Biomarcador"
        ).to_excel(
            writer,
            sheet_name="Comparacion"
        )

        tabla_medias_paciente.to_excel(
            writer,
            sheet_name="Medias_paciente"
        )

        tabla_varianzas_paciente.to_excel(
            writer,
            sheet_name="Varianzas_paciente"
        )

        tabla_desv_paciente.to_excel(
            writer,
            sheet_name="Desv_paciente"
        )

        tabla_conteo.to_excel(
            writer,
            sheet_name="Conteo_dias",
            index=False
        )

    print(f"\nExcel guardado correctamente: {nombre_excel}")


# %%
grupo_paciente = df_diario.groupby("subject#")

iqr_paciente = (
    grupo_paciente[variables_acusticas].quantile(0.75)
    - grupo_paciente[variables_acusticas].quantile(0.25)
)

variabilidad_iqr = iqr_paciente.agg(
    ["mean", "median", "std", "min", "max"]
).T

variabilidad_iqr.columns = [
    "Media IQR", "Mediana IQR",
    "Desv. típica", "Mínimo", "Máximo"
]

print(variabilidad_iqr.round(6))

# %%
comparacion = pd.DataFrame(index=variables_acusticas)

# Variabilidad entre pacientes: desviación típica de sus medias
comparacion["Interindividual"] = medias_paciente.std()

# Variabilidad dentro de pacientes: media de las desviaciones típicas
comparacion["Intraindividual"] = desv_paciente.mean()

# Relación descriptiva entre ambas
comparacion["Relacion_inter_intra"] = (
    comparacion["Interindividual"] /
    comparacion["Intraindividual"]
)

print(comparacion.round(6))

# %%
variables_visualizar = [
    "Jitter(%)",
    "Shimmer",
    "NHR",
    "HNR",
    "PPE"
]

for variable in variables_visualizar:

    plt.figure(figsize=(12, 6))

    for paciente, datos in df_diario.groupby("subject#"):

        plt.plot(
            datos["test_time"],
            datos[variable],
            alpha=0.35,
            linewidth=0.8
        )

    plt.title(f"Evolución temporal de {variable} por paciente")
    plt.xlabel("Tiempo de seguimiento (días)")
    plt.ylabel(variable)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

# %%

import pandas as pd
import numpy as np

# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

# DataFrame que contiene las medias diarias
df_analisis = df_diario.copy()

# Si quieres utilizar el DataFrame filtrado, sustituye
# la línea anterior por:
# df_analisis = df_diario_filtrado.copy()

variables_acusticas = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5",
    "Jitter:DDP", "Shimmer", "Shimmer(dB)", "Shimmer:APQ3",
    "Shimmer:APQ5", "Shimmer:APQ11", "Shimmer:DDA",
    "NHR", "HNR", "RPDE", "DFA", "PPE"
]

# Comprobar columnas necesarias
columnas_faltantes = [
    v for v in variables_acusticas
    if v not in df_analisis.columns
]

if "subject#" not in df_analisis.columns:
    raise ValueError("No existe la columna 'subject#'.")

if columnas_faltantes:
    raise ValueError(
        f"Faltan estas variables: {columnas_faltantes}"
    )

# Trabajar únicamente con identificador y biomarcadores
datos = df_analisis[
    ["subject#"] + variables_acusticas
].copy()

# Asegurar formato numérico
datos[variables_acusticas] = (
    datos[variables_acusticas]
    .apply(pd.to_numeric, errors="coerce")
    .replace([np.inf, -np.inf], np.nan)
)

# ============================================================
# 2. AGRUPACIÓN POR PACIENTE
# ============================================================

grupo = datos.groupby("subject#")

# Número de días disponibles para cada paciente y variable
n_observaciones = grupo[variables_acusticas].count()

# Media de cada biomarcador por paciente
medias_paciente = grupo[variables_acusticas].mean()

# Varianza de cada biomarcador por paciente
varianzas_paciente = grupo[variables_acusticas].var(ddof=1)

# Desviación típica de cada biomarcador por paciente
desv_paciente = grupo[variables_acusticas].std(ddof=1)

# ============================================================
# 3. VARIABILIDAD INTERINDIVIDUAL
# ============================================================

# Estadísticos calculados sobre las medias de los pacientes
tabla_inter = pd.DataFrame({
    "Media": medias_paciente.mean(),
    "Mediana": medias_paciente.median(),
    "Desv_tipica": medias_paciente.std(ddof=1),
    "Varianza": medias_paciente.var(ddof=1),
    "Minimo": medias_paciente.min(),
    "Q1": medias_paciente.quantile(0.25),
    "Q3": medias_paciente.quantile(0.75),
    "Maximo": medias_paciente.max()
})

tabla_inter["IQR"] = (
    tabla_inter["Q3"] - tabla_inter["Q1"]
)

tabla_inter["CV_porcentaje"] = (
    tabla_inter["Desv_tipica"]
    / tabla_inter["Media"].abs()
    * 100
)

# Número de pacientes que aportan una media válida
tabla_inter["N_pacientes"] = medias_paciente.count()

# ============================================================
# 4. VARIABILIDAD INTRAINDIVIDUAL
# ============================================================

# Resumen de las varianzas individuales
tabla_intra = pd.DataFrame({
    "Media_varianzas_individuales": (
        varianzas_paciente.mean()
    ),
    "Mediana_varianzas_individuales": (
        varianzas_paciente.median()
    ),
    "Desv_varianzas_entre_pacientes": (
        varianzas_paciente.std(ddof=1)
    ),
    "Min_varianza_individual": (
        varianzas_paciente.min()
    ),
    "Q1_varianza_individual": (
        varianzas_paciente.quantile(0.25)
    ),
    "Q3_varianza_individual": (
        varianzas_paciente.quantile(0.75)
    ),
    "Max_varianza_individual": (
        varianzas_paciente.max()
    ),

    # También conservamos las desviaciones típicas
    "Media_desv_individuales": (
        desv_paciente.mean()
    ),
    "Mediana_desv_individuales": (
        desv_paciente.median()
    ),
    "Desv_desv_entre_pacientes": (
        desv_paciente.std(ddof=1)
    ),
    "Min_desv_individual": (
        desv_paciente.min()
    ),
    "Max_desv_individual": (
        desv_paciente.max()
    )
})

tabla_intra["CV_desv_individuales_porcentaje"] = (
    tabla_intra["Desv_desv_entre_pacientes"]
    / tabla_intra["Media_desv_individuales"]
    * 100
)

tabla_intra["N_pacientes"] = varianzas_paciente.count()

# ============================================================
# 5. VARIANZA INTRAINDIVIDUAL AGRUPADA
# ============================================================

# Grados de libertad de cada paciente
grados_libertad = (n_observaciones - 1).clip(lower=0)

# Suma de cuadrados dentro de cada paciente
suma_cuadrados_intra = (
    varianzas_paciente.fillna(0) * grados_libertad
).sum()

# Total de grados de libertad
total_grados_libertad = grados_libertad.sum()

# Varianza intraindividual agrupada
var_intra_agrupada = (
    suma_cuadrados_intra
    / total_grados_libertad.replace(0, np.nan)
)

# ============================================================
# 6. COMPARACIÓN INTERINDIVIDUAL / INTRAINDIVIDUAL
# ============================================================

var_interindividual = tabla_inter["Varianza"]

# Media de varianzas individuales: todos los pacientes
# tienen el mismo peso
var_intra_media = (
    tabla_intra["Media_varianzas_individuales"]
)

tabla_comparacion = pd.DataFrame({
    "Varianza_interindividual": var_interindividual,
    "Varianza_intra_media": var_intra_media,
    "Varianza_intra_agrupada": var_intra_agrupada,

    "Desv_tipica_interindividual": (
        tabla_inter["Desv_tipica"]
    ),

    "Media_desv_tipicas_intraindividuales": (
        tabla_intra["Media_desv_individuales"]
    ),

    "Desv_tipica_intra_agrupada": (
        np.sqrt(var_intra_agrupada)
    )
})

# Relación entre varianzas
tabla_comparacion["Relacion_inter_intra_media"] = (
    tabla_comparacion["Varianza_interindividual"]
    / tabla_comparacion["Varianza_intra_media"]
)

tabla_comparacion["Relacion_inter_intra_agrupada"] = (
    tabla_comparacion["Varianza_interindividual"]
    / tabla_comparacion["Varianza_intra_agrupada"]
)

# ============================================================
# 7. RESULTADOS INDIVIDUALES
# ============================================================

# Tabla de medias por paciente
tabla_medias_paciente = medias_paciente.copy()
tabla_medias_paciente.index.name = "Paciente"

# Tabla de varianzas por paciente
tabla_varianzas_paciente = varianzas_paciente.copy()
tabla_varianzas_paciente.index.name = "Paciente"

# Tabla de desviaciones típicas por paciente
tabla_desv_paciente = desv_paciente.copy()
tabla_desv_paciente.index.name = "Paciente"

# Número de observaciones diarias por paciente
tabla_conteo = (
    datos.groupby("subject#")
    .size()
    .reset_index(name="Numero_dias")
)

# ============================================================
# 8. MOSTRAR RESULTADOS
# ============================================================

print("\nVARIABILIDAD INTERINDIVIDUAL")
print(tabla_inter.round(8))

print("\nVARIABILIDAD INTRAINDIVIDUAL")
print(tabla_intra.round(8))

print("\nCOMPARACIÓN DE VARIANZAS")
print(tabla_comparacion.round(8))

# ============================================================
# 9. EXPORTACIÓN A EXCEL
# ============================================================

nombre_excel = "Analisis_variabilidad_TFM.xlsx"

if not os.path.exists(nombre_excel):
    with pd.ExcelWriter(nombre_excel, engine="openpyxl") as writer:

        tabla_inter.rename_axis(
            "Biomarcador"
        ).to_excel(
            writer,
            sheet_name="Interindividual"
        )

        tabla_intra.rename_axis(
            "Biomarcador"
        ).to_excel(
            writer,
            sheet_name="Intraindividual"
        )

        tabla_comparacion.rename_axis(
            "Biomarcador"
        ).to_excel(
            writer,
            sheet_name="Comparacion"
        )

        tabla_medias_paciente.to_excel(
            writer,
            sheet_name="Medias_paciente"
        )

        tabla_varianzas_paciente.to_excel(
            writer,
            sheet_name="Varianzas_paciente"
        )

        tabla_desv_paciente.to_excel(
            writer,
            sheet_name="Desv_paciente"
        )

        tabla_conteo.to_excel(
            writer,
            sheet_name="Conteo_dias",
            index=False
        )

    print(f"\nExcel guardado correctamente: {nombre_excel}")
else:
    print(f"\nEl archivo '{nombre_excel}' ya existe. No se ha generado de nuevo.")


# %%


df_analisis = df_diario.copy()

variables_acusticas = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5",
    "Jitter:DDP", "Shimmer", "Shimmer(dB)", "Shimmer:APQ3",
    "Shimmer:APQ5", "Shimmer:APQ11", "Shimmer:DDA",
    "NHR", "HNR", "RPDE", "DFA", "PPE"
]

# ============================================================
# 2. PREPARACIÓN DE LOS DATOS
# ============================================================

datos = df_analisis[
    ["subject#"] + variables_acusticas
].copy()

datos[variables_acusticas] = (
    datos[variables_acusticas]
    .apply(pd.to_numeric, errors="coerce")
    .replace([np.inf, -np.inf], np.nan)
)

# ============================================================
# 3. VARIANZA DE CADA BIOMARCADOR POR PACIENTE
# ============================================================

varianzas_paciente = (
    datos
    .groupby("subject#")[variables_acusticas]
    .var(ddof=1)
)

# Desviación típica individual, para conservarla también
desv_paciente = (
    datos
    .groupby("subject#")[variables_acusticas]
    .std(ddof=1)
)

# ============================================================
# 4. TABLA DESCRIPTIVA INTRAINDIVIDUAL
# ============================================================

tabla_intra = pd.DataFrame(index=variables_acusticas)

# Estadísticos sobre las varianzas individuales
tabla_intra["Media"] = varianzas_paciente.mean()

tabla_intra["Mediana"] = varianzas_paciente.median()

tabla_intra["Desv_tipica"] = (
    varianzas_paciente.std(ddof=1)
)

tabla_intra["Varianza"] = (
    varianzas_paciente.var(ddof=1)
)

tabla_intra["Minimo"] = varianzas_paciente.min()

tabla_intra["Q1"] = (
    varianzas_paciente.quantile(0.25)
)

tabla_intra["Q3"] = (
    varianzas_paciente.quantile(0.75)
)

tabla_intra["Maximo"] = varianzas_paciente.max()

tabla_intra["IQR"] = (
    tabla_intra["Q3"] - tabla_intra["Q1"]
)

tabla_intra["CV_porcentaje"] = (
    tabla_intra["Desv_tipica"]
    / tabla_intra["Media"].abs()
    * 100
)

tabla_intra["N_pacientes"] = (
    varianzas_paciente.count()
)

# ============================================================
# 5. MOSTRAR RESULTADOS
# ============================================================

print("\nVARIABILIDAD INTRAINDIVIDUAL")

print(tabla_intra.round(10).to_string())

# ============================================================
# 6. EXPORTAR A UN NUEVO EXCEL
# ============================================================

nombre_excel = "Analisis_intraindividual_TFM.xlsx"

with pd.ExcelWriter(
    nombre_excel,
    engine="openpyxl"
) as writer:

    # Tabla principal
    tabla_intra.rename_axis(
        "Biomarcador"
    ).to_excel(
        writer,
        sheet_name="Intraindividual"
    )

    # Varianzas individuales de cada paciente
    varianzas_paciente.rename_axis(
        "Paciente"
    ).to_excel(
        writer,
        sheet_name="Varianzas_paciente"
    )

    # Desviaciones típicas individuales
    desv_paciente.rename_axis(
        "Paciente"
    ).to_excel(
        writer,
        sheet_name="Desv_paciente"
    )

    # Número de días disponibles por paciente
    (
        datos.groupby("subject#")
        .size()
        .reset_index(name="Numero_dias")
        .to_excel(
            writer,
            sheet_name="Conteo_dias",
            index=False
        )
    )

print(f"\nArchivo generado: {nombre_excel}")


# %%
plt.figure(figsize=(16, 12))
corr_matrix = df.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', vmin=-1, vmax=1)
plt.title('Matriz de Correlación entre Biomarcadores Vocales')
plt.show()

# %%
import pandas as pd
import numpy as np

# Configuración del experimento
N_BASE = 8
UMBRAL = 3.5

# Asegurar el orden cronológico
df_ordenado = df_diario.sort_values(
    ["subject#", "dia_seguimiento"]
).copy()

referencias = []
resultados = []

for paciente, grupo in df_ordenado.groupby("subject#"):

    grupo = grupo.reset_index(drop=True)

    # Comprobar que quedan observaciones para evaluar
    if len(grupo) <= N_BASE:
        continue

    # Separación temporal
    basal = grupo.iloc[:N_BASE].copy()
    evaluacion = grupo.iloc[N_BASE:].copy()

    for variable in variables_acusticas:

        valores = basal[variable].dropna()

        # Estadísticos basales
        mediana = valores.median()
        mad = (valores - mediana).abs().median()

        # Estimación robusta de dispersión
        if mad > 0:
            escala = 1.4826 * mad
            metodo_escala = "MAD"

        else:
            q1 = valores.quantile(0.25)
            q3 = valores.quantile(0.75)
            iqr = q3 - q1

            if iqr > 0:
                escala = iqr / 1.349
                metodo_escala = "IQR"

            else:
                escala = np.nan
                metodo_escala = "No estimable"

        # Guardar referencia individual
        referencias.append({
            "subject#": paciente,
            "biomarcador": variable,
            "n_basal": len(valores),
            "mediana_basal": mediana,
            "MAD_basal": mad,
            "escala_robusta": escala,
            "metodo_escala": metodo_escala
        })

        # Calcular desviaciones en el periodo de evaluación
        if pd.notna(escala) and escala > 0:

            z = (
                evaluacion[variable] - mediana
            ) / escala

            evaluacion[f"{variable}_Z"] = z

            evaluacion[f"{variable}_anomalia"] = (
                z.abs() > UMBRAL
            )

        else:
            evaluacion[f"{variable}_Z"] = np.nan
            evaluacion[f"{variable}_anomalia"] = pd.NA

    resultados.append(evaluacion)

# Convertir resultados a DataFrames
df_referencias = pd.DataFrame(referencias)

df_detecciones = pd.concat(
    resultados,
    ignore_index=True
) if resultados else pd.DataFrame()

print("Referencias construidas:", df_referencias.shape)
print("Observaciones evaluadas:", df_detecciones.shape)

# %%
print(df_referencias)

# %%
df_referencias.to_csv("Referencias.csv")

# %%
print(df_detecciones)

# %%
df_detecciones.to_csv("Detecciones.csv")


