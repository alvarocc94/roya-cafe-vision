# Diagnóstico de roya y ácaro rojo en hojas de café: del celular al dron

Proyecto final de **MCD8012 Visión Computacional** (UTEC, 2026).
Integrantes: Jair Hurtado, Alvaro Colquicocha, Enrique Huasupoma, Ruben Coquil, Alex Valdez.

A partir de la foto de una hoja de café, el sistema:

1. **Encuentra la hoja** (segmentación con LR-ASPP MobileNetV3) y la alinea con su eje principal.
2. **La clasifica** en 6 clases: sana, ácaro rojo y roya de nivel 1 a 4 (ResNet18).
3. **Estima la severidad** como el porcentaje del área de la hoja con síntomas (umbralización HSV).
4. **Evalúa su uso desde un dron**: simula la resolución en el suelo de un dron a 4–30 m de altura y entrena con imágenes consistentes con esa resolución.

## Archivos

| Archivo | Contenido |
|---|---|
| `RoyaCafe_Final.ipynb` | **Cuaderno final**, ya ejecutado: el flujo completo en celdas cortas (Partes 0 a 8) |
| `roya_cafe.py` | Funciones del proyecto, en el mismo orden del cuaderno (datos, hoja, segmentación, clasificación, severidad, dron, demo) |
| `resultados/metricas_final.json` | Métricas del cuaderno final |
| `resultados/metricas.json` | Métricas de la línea base del perfil (ResNet18 a 224 × 224), usadas como comparación |
| `resultados/particion.csv` | Partición train / val / test por planta (la misma del perfil) |
| `figuras/` | Figuras del cuaderno final y del informe |
| `modelos/` | Pesos del segmentador, del clasificador de celular y del clasificador multialtura para dron |

## Cómo ejecutarlo

1. Descargar **RoCoLe** de Mendeley Data (doi:[10.17632/c5yvn32dzg.2](https://doi.org/10.17632/c5yvn32dzg.2)) y descomprimirlo.
2. Crear un entorno con Python 3.12 e instalar `pip install -r requirements.txt` (todo corre en CPU).
3. En la celda de la Parte 0, ajustar `dir_datos` (carpeta con `Photos/` y `Annotations/`) y `dir_trabajo`
   (carpeta de trabajo, fuera de Google Drive, donde se guardan la caché y los modelos).
4. Para no reentrenar, copiar los archivos de `modelos/` a `dir_trabajo/modelos/` (segmentador, clasificador de celular
   y clasificador multialtura). Los modelos que falten se entrenan solos: los 6 modelos por altura de la Parte 6 toman
   ≈1 h y todo desde cero ≈2.5 h en un i5 de 4 núcleos.
5. La demo es `rc.diagnosticar(foto, segmentador, clasificador, altura=None)` (Parte 7); con `altura` (en metros)
   simula la vista de un dron.

## Datos

Parraga-Alava, J., Cusme, K., Loor, A., & Santander, E. (2019). RoCoLe: A robusta coffee leaf images dataset for
evaluation of machine learning based methods in plant diseases recognition. *Data in Brief*, 25, 104414. Licencia CC BY 4.0.
