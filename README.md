# Diagnóstico de roya y ácaro rojo en hojas de café: del celular al dron

Proyecto final de **MCD8012 Visión Computacional** (UTEC, 2026).
Integrantes: Jair Hurtado, Alvaro Colquicocha, Enrique Huasupoma, Ruben Coquil, Alex Valdez.

A partir de la foto de una hoja de café, el sistema:

1. **Encuentra la hoja** (segmentación con LR-ASPP MobileNetV3).
2. **La alinea** con su eje principal.
3. **La clasifica** en 6 clases: sana, ácaro rojo y roya de nivel 1 a 4 (ResNet18).
4. **Mide la severidad** como el porcentaje de la hoja con síntomas (umbrales HSV).

Además, simula la vista de un dron a 4–30 m de altura y entrena con imágenes consistentes con esa resolución.

![Diagrama del sistema](figuras/informe_diagrama.png)

## Resultados en test (220 fotos de 55 plantas no vistas)

| Modelo | F1 macro | Accuracy | Recall enferma | Falsas alarmas |
|---|---|---|---|---|
| Línea base (perfil A): ResNet18 con la foto completa | 0.39 | 0.63 | 0.94 | 16 |
| Perfil B: hoja recortada a mano | 0.48 | 0.70 | 0.95 | 8 |
| **Sistema final, solo con la foto** | **0.47** | **0.73** | **0.95** (105 de 111) | **6** |

## Probar la demo (sin descargar los datos)

```
git clone https://github.com/alvarocc94/roya-cafe-vision.git
cd roya-cafe-vision
pip install -r requirements.txt
```

Con Python 3.12; no necesita GPU. Luego abrir `Demo_RoyaCafe.ipynb` en VS Code o Jupyter, poner `DATOS = None` y `TRABAJO = 'trabajo'`, y ejecutar las partes 1 a 4.
Usan los modelos de `modelos/` y las ocho fotos de `ejemplos/`. Para diagnosticar una foto propia:

```python
rc.diagnosticar('mi_foto.jpg', segmentador, clasificador)            # con altura=6 simula un dron a 6 m
```

## Archivos

| Archivo | Contenido |
|---|---|
| `Demo_RoyaCafe.ipynb` | **Demo** corta: una hoja paso a paso, aciertos y errores, dron, y evaluación en vivo |
| `RoyaCafe_Final.ipynb` | **Cuaderno final**, ya ejecutado: datos, modelos, evaluación, severidad y dron |
| `roya_cafe.py` | Funciones del proyecto, por partes |
| `modelos/` | Pesos del segmentador, del clasificador de celular y del clasificador multialtura para dron |
| `ejemplos/` | Ocho fotos de test (5 aciertos y 3 errores típicos) con su clase real |
| `resultados/` | Métricas finales (`metricas_final.json`), métricas del perfil (`metricas.json`) y partición por planta (`particion.csv`) |
| `figuras/` | Figuras de los cuadernos y del informe |

## Repetir todo el cuaderno final

1. Descargar **RoCoLe** de Mendeley Data (doi:[10.17632/c5yvn32dzg.2](https://doi.org/10.17632/c5yvn32dzg.2)) y descomprimirlo.
2. En la Parte 0 de `RoyaCafe_Final.ipynb`, poner en `dir_datos` la carpeta que contiene `Photos/` y `Annotations/`, y en `dir_trabajo`
   una carpeta para la caché y los modelos (fuera de Google Drive).
3. Ejecutar. Los tres modelos principales se cargan de `modelos/`; los seis modelos por altura de la Parte 6 se entrenan la primera vez
   (≈1 h en un i5 de 4 núcleos). Todo desde cero, con `reentrenar=True`, toma ≈2.5 h.

## Datos

Las fotos de `ejemplos/` y de las figuras son de RoCoLe, licencia CC BY 4.0: Parraga-Alava, J., Cusme, K., Loor, A., & Santander, E. (2019).
RoCoLe: A robusta coffee leaf images dataset for evaluation of machine learning based methods in plant diseases recognition.
*Data in Brief*, 25, 104414.
