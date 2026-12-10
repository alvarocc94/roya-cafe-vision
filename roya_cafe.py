"""Roya del café · funciones del proyecto final de MCD8012 Visión Computacional (UTEC, 2026).

El cuaderno RoyaCafe_Final.ipynb usa este módulo en el mismo orden en que está escrito:
  1. Datos           leer RoCoLe, partición por planta y fotos duplicadas
  2. Hoja            reducir a una escala física conocida y alinear la hoja
  3. Segmentación    encontrar la hoja en la foto (LR-ASPP MobileNetV3)
  4. Clasificación   sana / ácaro rojo / roya 1–4 (ResNet18)
  5. Severidad       % del área de la hoja con síntomas (umbral HSV)
  6. Dron            simular la resolución de un dron y entrenar con ella
  7. Demo            diagnosticar(foto)
"""
import copy
import csv
import hashlib
import inspect
import io
import json
import math
import random
import re
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights
from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights, lraspp_mobilenet_v3_large

# =====================================================================================
# 0. Configuración
# =====================================================================================
CLASES = ['healthy', 'red_spider_mite', 'rust_level_1', 'rust_level_2', 'rust_level_3', 'rust_level_4']
NOMBRES = ['Sana', 'Ácaro rojo', 'Roya 1', 'Roya 2', 'Roya 3', 'Roya 4']
SEED = 20261206
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DIR_DATOS = DIR_BASE = DIR_MODELOS = None
DIR_FIG, DIR_RES = Path('figuras'), Path('resultados')
REENTRENAR = False

AZUL, NARANJA, AQUA, GRIS = '#2a78d6', '#eb6834', '#1baf7a', '#8a8984'
CMAP_AZUL = LinearSegmentedColormap.from_list('azul', ['#fcfcfb', '#cde2fb', '#6da7ec', '#2a78d6', '#1c5cab', '#0d366b'])


def configurar(dir_datos=None, dir_trabajo='trabajo', reentrenar=False):
    """Fija rutas, semillas y estilo de gráficos. Sin `dir_datos` solo se puede diagnosticar fotos sueltas (demo)."""
    global DIR_DATOS, DIR_BASE, DIR_MODELOS, REENTRENAR
    DIR_DATOS, REENTRENAR = Path(dir_datos) if dir_datos else None, reentrenar
    DIR_BASE, DIR_MODELOS = Path(dir_trabajo) / 'base896', Path(dir_trabajo) / 'modelos'
    assert DIR_DATOS is None or (DIR_DATOS / 'Photos').is_dir(), f'No se encontró {DIR_DATOS}/Photos'
    for sub in ('img', 'mascara', 'hoja', 'hoja_mascara', 'hoja_seg', 'hoja_seg_mascara'):
        (DIR_BASE / sub).mkdir(parents=True, exist_ok=True)
    for d in (DIR_MODELOS, DIR_FIG, DIR_RES):
        d.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    plt.rcParams.update({
        'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'font.size': 9,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': GRIS,
        'axes.labelcolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
        'grid.color': '#e6e5e0', 'grid.linewidth': 0.6,
    })
    print(f'Dispositivo: {DEVICE} | hilos CPU: {torch.get_num_threads()} | carpeta de trabajo: {dir_trabajo}')


def buscar_modelo(archivo):
    """Ruta de un modelo entrenado: en la carpeta de trabajo o, si no está ahí, en ./modelos (los que trae el repositorio)."""
    ruta = DIR_MODELOS / archivo
    return Path('modelos') / archivo if not ruta.exists() and (Path('modelos') / archivo).exists() else ruta


def mostrar_codigo(funcion):
    """Muestra en el cuaderno el código de una función de este módulo."""
    from IPython.display import Markdown, display
    display(Markdown(f'```python\n{inspect.getsource(funcion)}```'))


# =====================================================================================
# 1. Datos: anotaciones, partición por planta y duplicados
# =====================================================================================
def cargar_datos(ruta_particion):
    """Lee las anotaciones de RoCoLe y la partición train/val/test por planta del perfil."""
    csv.field_size_limit(10 ** 9)
    registros = []
    with open(DIR_DATOS / 'Annotations' / 'RoCoLE-csv.csv', encoding='utf-8') as f:
        for fila in csv.DictReader(f):
            etiqueta = json.loads(fila['Label'])
            archivo = fila['External ID']
            m = re.match(r'(C\d+P\d+)([HE])', archivo, re.I)
            registros.append({
                'archivo': archivo,
                'planta': m.group(1).upper(),
                'lado': 'haz' if m.group(2).upper() == 'H' else 'envés',   # H = cara superior, E = inferior
                'clase': CLASES.index(etiqueta['classification']),
                'poligono': [(p['x'], p['y']) for p in etiqueta['Leaf'][0]['geometry']],
            })
    with open(ruta_particion, encoding='utf-8') as f:
        particion = {fila['archivo']: fila['particion'] for fila in csv.DictReader(f)}
    idx = {s: np.array([i for i, r in enumerate(registros) if particion[r['archivo']] == s]) for s in ('train', 'val', 'test')}
    return SimpleNamespace(registros=registros, etiquetas=np.array([r['clase'] for r in registros]),
                           lados=np.array([r['lado'] for r in registros]), **idx)


def resumen(datos):
    """Tabla de fotos por clase y partición."""
    print(f'{"clase":12s}' + ''.join(f'{s:>8s}' for s in ('train', 'val', 'test', 'total')))
    for c, n in enumerate(NOMBRES):
        cuenta = [int(np.sum(datos.etiquetas[getattr(datos, s)] == c)) for s in ('train', 'val', 'test')]
        print(f'{n:12s}' + ''.join(f'{x:8d}' for x in cuenta + [sum(cuenta)]))
    print(f'{"total":12s}' + ''.join(f'{len(getattr(datos, s)):8d}' for s in ('train', 'val', 'test')) + f'{len(datos.registros):8d}')


def buscar_duplicados(datos):
    """Fotos idénticas byte a byte (mismo MD5) con distinto nombre de archivo."""
    md5 = [hashlib.md5((DIR_DATOS / 'Photos' / r['archivo']).read_bytes()).hexdigest() for r in datos.registros]
    grupos = {}
    for i, h in enumerate(md5):
        grupos.setdefault(h, []).append(i)
    grupos = [g for g in grupos.values() if len(g) > 1]
    md5_train_val = {md5[i] for i in np.concatenate([datos.train, datos.val])}
    datos.test_con_copia = np.array([md5[i] in md5_train_val for i in datos.test])
    print(f'Archivos duplicados: {sum(len(g) - 1 for g in grupos)} | '
          f'pares con etiqueta distinta: {sum(len({datos.etiquetas[i] for i in g}) > 1 for g in grupos)} | '
          f'fotos de test con copia en train/val: {datos.test_con_copia.sum()}')
    for g in [g for g in grupos if len({datos.etiquetas[i] for i in g}) > 1][:3]:
        print('  ej.:', ' = '.join(f'{datos.registros[i]["archivo"]} ({NOMBRES[datos.etiquetas[i]]})' for i in g))


# =====================================================================================
# 2. Hoja: escala física conocida y alineación
# =====================================================================================
ANCHO_BASE = 896                      # todas las fotos se reducen a este ancho
ESCENA_MM = 350                       # ancho aproximado de la escena a 20–30 cm con un celular
MM_POR_PX = ESCENA_MM / ANCHO_BASE    # ≈ 0.39 mm por píxel
TAM_HOJA = (384, 128)                 # hoja alineada que recibe el clasificador (ancho, alto)


def ruta_base(sub, archivo, ext='.jpg'):
    return DIR_BASE / sub / (Path(archivo).stem + ext)


def abrir_reducida(ruta, ancho=ANCHO_BASE):
    """Abre una foto y la reduce a `ancho` píxeles; devuelve la imagen y el factor de escala."""
    im = Image.open(ruta)
    w0, h0 = im.size
    s = ancho / w0
    im.draft('RGB', (int(w0 * s), int(h0 * s)))
    return im.convert('RGB').resize((ancho, round(h0 * s)), Image.BILINEAR), s


def mascara_poligono(poligono, escala, tam):
    m = Image.new('L', tam, 0)
    ImageDraw.Draw(m).polygon([(x * escala, y * escala) for x, y in poligono], fill=255)
    return m


def alinear(im, mascara, margen=0.04):
    """Rota la hoja según el eje principal de su máscara (PCA) y la recorta."""
    ys, xs = np.nonzero(np.array(mascara) > 0)
    pts = np.stack([xs, ys], 1).astype(float)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts[::max(1, len(pts) // 4000)] - c, full_matrices=False)
    angulo = math.degrees(math.atan2(vt[0, 1], vt[0, 0]))
    pad = max(im.size) // 2
    centro = (c[0] + pad, c[1] + pad)
    im_r = ImageOps.expand(im, pad).rotate(angulo, resample=Image.BILINEAR, center=centro)
    m_r = ImageOps.expand(mascara, pad).rotate(angulo, resample=Image.NEAREST, center=centro)
    x0, y0, x1, y1 = m_r.getbbox()
    dx, dy = margen * (x1 - x0), margen * (y1 - y0)
    caja = (int(x0 - dx), int(y0 - dy), int(x1 + dx), int(y1 + dy))
    return im_r.crop(caja), m_r.crop(caja)


def preparar_cache(datos):
    """Guarda cada foto reducida, su máscara y la hoja alineada (solo la primera vez)."""
    t0 = time.time()
    for r in datos.registros:
        if ruta_base('hoja_mascara', r['archivo'], '.png').exists():
            continue
        im, s = abrir_reducida(DIR_DATOS / 'Photos' / r['archivo'])
        m = mascara_poligono(r['poligono'], s, im.size)
        im.save(ruta_base('img', r['archivo']), quality=95)
        m.save(ruta_base('mascara', r['archivo'], '.png'))
        hoja, hoja_m = alinear(im, m)
        hoja.save(ruta_base('hoja', r['archivo']), quality=95)
        hoja_m.save(ruta_base('hoja_mascara', r['archivo'], '.png'))
    datos.largos_mm = np.array([Image.open(ruta_base('hoja', r['archivo'])).size[0] for r in datos.registros]) * MM_POR_PX
    print(f'Caché lista en {time.time() - t0:.0f} s | largo del recorte de hoja: mediana {np.median(datos.largos_mm):.0f} mm')


def figura_alineacion(datos, archivo):
    """Foto con el polígono anotado y la hoja alineada que recibe el clasificador."""
    im = Image.open(ruta_base('img', archivo))
    m = np.array(Image.open(ruta_base('mascara', archivo, '.png'))) > 0
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.6), gridspec_kw={'width_ratios': [1, 1.6]})
    axs[0].imshow(im)
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        axs[0].plot(c[:, 0, 0], c[:, 0, 1], color='#ffd400', linewidth=1.2)
    axs[0].set_title(f'{archivo} · {im.size[0]}×{im.size[1]} px (≈{MM_POR_PX:.2f} mm/px)', fontsize=8)
    axs[1].imshow(Image.open(ruta_base('hoja', archivo)).resize(TAM_HOJA))
    axs[1].set_title(f'Hoja alineada · {TAM_HOJA[0]}×{TAM_HOJA[1]} px', fontsize=8)
    for ax in axs:
        ax.axis('off')
    plt.tight_layout()
    plt.show()


# =====================================================================================
# 3. Segmentación de la hoja
# =====================================================================================
TAM_SEG = (448, 256)
normalizar = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
a_tensor = transforms.ToTensor()


class SegHojas(Dataset):
    """Pares (foto, máscara hoja/fondo) a 448×256; en entrenamiento, volteos y cambios de color."""
    jitter = transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2)

    def __init__(self, datos, indices, entrenar=False):
        self.archivos = [datos.registros[i]['archivo'] for i in indices]
        self.entrenar = entrenar

    def __len__(self):
        return len(self.archivos)

    def __getitem__(self, i):
        im = Image.open(ruta_base('img', self.archivos[i])).resize(TAM_SEG, Image.BILINEAR)
        m = Image.open(ruta_base('mascara', self.archivos[i], '.png')).resize(TAM_SEG, Image.NEAREST)
        if self.entrenar:
            if random.random() < 0.5:
                im, m = ImageOps.mirror(im), ImageOps.mirror(m)
            if random.random() < 0.5:
                im, m = ImageOps.flip(im), ImageOps.flip(m)
            im = self.jitter(im)
        return normalizar(a_tensor(im)), torch.from_numpy((np.array(m) > 0).astype(np.int64))


def crear_segmentador(preentrenado=True):
    """LR-ASPP MobileNetV3-Large con salida de 2 clases (fondo, hoja)."""
    if not preentrenado:
        return lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2).to(DEVICE)
    modelo = lraspp_mobilenet_v3_large(weights=LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1)
    cab = modelo.classifier
    cab.low_classifier = nn.Conv2d(cab.low_classifier.in_channels, 2, 1)
    cab.high_classifier = nn.Conv2d(cab.high_classifier.in_channels, 2, 1)
    return modelo.to(DEVICE)


def iou_lote(logits, y):
    pred = logits.argmax(1)
    inter = ((pred == 1) & (y == 1)).sum((1, 2)).float()
    union = ((pred == 1) | (y == 1)).sum((1, 2)).float().clamp(min=1)
    return (inter / union).tolist()


def entrenar_segmentador(datos, epochs):
    modelo = crear_segmentador()
    ld_tr = DataLoader(SegHojas(datos, datos.train, True), batch_size=8, shuffle=True)
    ld_va = DataLoader(SegHojas(datos, datos.val), batch_size=16)
    opt = torch.optim.Adam(modelo.parameters(), lr=5e-4, weight_decay=1e-4)
    mejor = (-1.0, None)
    for ep in range(1, epochs + 1):
        t0 = time.time()
        modelo.train()
        for x, y in ld_tr:
            opt.zero_grad()
            loss = F.cross_entropy(modelo(x.to(DEVICE))['out'], y.to(DEVICE))
            loss.backward()
            opt.step()
        modelo.eval()
        with torch.no_grad():
            iou = float(np.mean(sum((iou_lote(modelo(x.to(DEVICE))['out'], y.to(DEVICE)) for x, y in ld_va), [])))
        if iou > mejor[0]:
            mejor = (iou, copy.deepcopy(modelo.state_dict()))
        print(f'Época {ep:2d} | loss {loss.item():.3f} | IoU val {iou:.3f} | {time.time() - t0:.0f} s')
    modelo.load_state_dict(mejor[1])
    return modelo


def obtener_segmentador(datos=None, epochs=12):
    """Carga el segmentador guardado o lo entrena (≈1 h en CPU)."""
    ruta = buscar_modelo('segmentador_lraspp.pt')
    if ruta.exists() and not REENTRENAR:
        modelo = crear_segmentador(preentrenado=False)
        modelo.load_state_dict(torch.load(ruta, map_location=DEVICE))
        print('Segmentador cargado de', ruta)
    else:
        modelo = entrenar_segmentador(datos, epochs)
        torch.save(modelo.state_dict(), DIR_MODELOS / ruta.name)
    return modelo.eval()


@torch.no_grad()
def segmentar(modelo, im):
    """Foto (PIL, resolución base) → máscara de la hoja principal (PIL 'L', 0/255)."""
    x = normalizar(a_tensor(im.resize(TAM_SEG, Image.BILINEAR))).unsqueeze(0).to(DEVICE)
    prob = torch.softmax(modelo(x)['out'], 1)[:, 1:2]
    prob = F.interpolate(prob, size=(im.size[1], im.size[0]), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
    m = (prob > 0.5).astype(np.uint8)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return Image.new('L', im.size, 255)                       # sin hoja: usar toda la imagen
    m = (comp == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)   # componente más grande
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))       # cerrar bordes
    contornos, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lleno = np.zeros_like(m)
    cv2.drawContours(lleno, contornos, -1, 1, thickness=-1)                     # rellenar huecos
    return Image.fromarray(lleno * 255)


def evaluar_segmentacion(modelo, datos):
    """IoU en test y recortes de hoja hechos con la máscara predicha (para la evaluación de punta a punta)."""
    ious = []
    for i in datos.test:
        a = datos.registros[i]['archivo']
        im = Image.open(ruta_base('img', a))
        m_pred = segmentar(modelo, im)
        mp = np.array(m_pred) > 0
        mg = np.array(Image.open(ruta_base('mascara', a, '.png'))) > 0
        ious.append((mp & mg).sum() / max((mp | mg).sum(), 1))
        hoja, hoja_m = alinear(im, m_pred)
        hoja.save(ruta_base('hoja_seg', a), quality=95)
        hoja_m.save(ruta_base('hoja_seg_mascara', a, '.png'))
    ious = np.array(ious)
    print(f'IoU test: media {ious.mean():.3f} | mediana {np.median(ious):.3f} | IoU < 0.5: {np.mean(ious < 0.5):.1%}')
    return ious


def figura_segmentacion(modelo, datos, ious):
    """Casos mediano, mejor y peor del segmentador en test."""
    orden = np.argsort(ious)
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.4))
    for ax, k in zip(axs, [orden[len(orden) // 2], orden[-1], orden[0]]):
        a = datos.registros[datos.test[k]]['archivo']
        im = np.array(Image.open(ruta_base('img', a)))
        mp = np.array(segmentar(modelo, Image.fromarray(im))) > 0
        mg = np.array(Image.open(ruta_base('mascara', a, '.png'))) > 0
        vis = im.copy()
        vis[mp & ~mg] = (0.5 * vis[mp & ~mg] + [127, 0, 0]).astype(np.uint8)
        vis[mg & ~mp] = (0.5 * vis[mg & ~mp] + [0, 0, 127]).astype(np.uint8)
        ax.imshow(vis)
        cs, _ = cv2.findContours(mp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            ax.plot(c[:, 0, 0], c[:, 0, 1], color='#ffd400', linewidth=1)
        ax.set_title(f'{a} · IoU {ious[k]:.2f}', fontsize=8)
        ax.axis('off')
    plt.suptitle('Contorno amarillo = predicción; rojo = sobra; azul = falta', fontsize=8, x=0.01, ha='left')
    plt.tight_layout()
    fig.savefig(DIR_FIG / 'final_segmentacion.png')
    plt.show()


# =====================================================================================
# 6. Dron (se define antes porque el Dataset del clasificador puede simular la altura)
# =====================================================================================
ALTURA_MIN, ALTURA_MAX = 4.0, 30.0


def gsd_mm(altura_m):
    """Resolución en el suelo de un DJI Phantom 4 RTK: H/36.5 cm por píxel (H en metros), en mm."""
    return altura_m * 10 / 36.5


def simular_dron(hoja, altura_m, rng, aleatorio=False):
    """Convierte una hoja fotografiada con celular en la hoja que vería un dron a `altura_m` metros."""
    escala = MM_POR_PX / gsd_mm(altura_m)                 # p. ej. 0.39 mm / 2.7 mm a 10 m ≈ 0.14
    if escala >= 1:
        return hoja
    w, h = hoja.size
    peq = hoja.resize((max(4, round(w * escala)), max(4, round(h * escala))), Image.LANCZOS)
    sigma = rng.uniform(0.3, 1.0) if aleatorio else 0.6    # desenfoque (óptica y movimiento)
    ruido = rng.uniform(0.0, 4.0) if aleatorio else 2.0    # ruido del sensor
    calidad = int(rng.uniform(60, 95)) if aleatorio else 80   # compresión JPEG
    peq = peq.filter(ImageFilter.GaussianBlur(sigma))
    arr = np.asarray(peq, dtype=np.float32) + rng.normal(0, ruido, (peq.size[1], peq.size[0], 3))
    buf = io.BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(buf, 'JPEG', quality=calidad)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


# =====================================================================================
# 4. Clasificación de la hoja alineada
# =====================================================================================
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomAffine(degrees=8, scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),   # sin cambiar el tono: el color de la roya informa
    transforms.ToTensor(),
    normalizar,
])
transform_eval = transforms.Compose([transforms.ToTensor(), normalizar])


class HojasAlineadas(Dataset):
    """Hojas alineadas de 384×128. fuente: 'hoja' (polígono anotado) u 'hoja_seg' (segmentador).
    altura: None (celular), metros fijos, o 'aleatoria' (entre 4 y 30 m) para simular un dron."""

    def __init__(self, datos, indices, fuente='hoja', altura=None, entrenar=False):
        self.datos, self.indices = datos, list(indices)
        self.fuente, self.altura, self.entrenar = fuente, altura, entrenar

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = self.indices[k]
        r = self.datos.registros[i]
        im = Image.open(ruta_base(self.fuente, r['archivo'])).convert('RGB')
        if self.altura is not None:
            rng = np.random.default_rng() if self.entrenar else np.random.default_rng(SEED + i)
            h = self.altura
            if h == 'aleatoria':
                h = math.exp(rng.uniform(math.log(ALTURA_MIN), math.log(ALTURA_MAX)))
            im = simular_dron(im, h, rng, aleatorio=self.entrenar)
        im = im.resize(TAM_HOJA, Image.BILINEAR)
        return (transform_train if self.entrenar else transform_eval)(im), r['clase']


def crear_clasificador(preentrenado=True):
    """ResNet18 de ImageNet: se ajustan layer3, layer4 y una capa nueva de 6 salidas."""
    modelo = models.resnet18(weights=ResNet18_Weights.DEFAULT if preentrenado else None)
    for nombre, p in modelo.named_parameters():
        p.requires_grad = nombre.startswith(('layer3', 'layer4'))
    modelo.fc = nn.Linear(modelo.fc.in_features, len(CLASES))
    return modelo.to(DEVICE)


def _epoca(modelo, loader, criterio, optimizer=None):
    entrenando = optimizer is not None
    modelo.train(entrenando)
    reales, predichas = [], []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.set_grad_enabled(entrenando):
            logits = modelo(x)
            if entrenando:
                optimizer.zero_grad()
                criterio(logits, y).backward()
                optimizer.step()
        reales += y.tolist()
        predichas += logits.argmax(1).tolist()
    return f1_score(reales, predichas, average='macro')


def obtener_clasificador(nombre, datos=None, epochs=12, altura=None, altura_val='igual', lr=3e-4):
    """Carga el modelo `nombre` si existe; si no, lo entrena y se queda con la época de mejor F1 macro en validación."""
    ruta, ruta_hist = buscar_modelo(f'{nombre}.pt'), buscar_modelo(f'{nombre}_hist.json')
    if ruta.exists() and not REENTRENAR:
        modelo = crear_clasificador(preentrenado=False)
        modelo.load_state_dict(torch.load(ruta, map_location=DEVICE))
        hist = json.loads(ruta_hist.read_text()) if ruta_hist.exists() else None      # historial, solo informativo
        print(f'{nombre}: cargado' + (f' (mejor época {hist["mejor_epoch"]}, F1 macro val {hist["mejor_f1_val"]:.3f})' if hist else ''))
        return modelo.eval()
    modelo = crear_clasificador()
    torch.manual_seed(SEED)
    n_por_clase = np.bincount(datos.etiquetas[datos.train], minlength=len(CLASES)).clip(min=1)
    pesos = torch.tensor(len(datos.train) / (len(CLASES) * n_por_clase), dtype=torch.float32)
    criterio = nn.CrossEntropyLoss(weight=pesos.to(DEVICE))           # pesa más las clases raras
    ld_tr = DataLoader(HojasAlineadas(datos, datos.train, altura=altura, entrenar=True), batch_size=32, shuffle=True)
    ld_va = DataLoader(HojasAlineadas(datos, datos.val, altura=altura if altura_val == 'igual' else altura_val), batch_size=64)
    opt = torch.optim.Adam([p for p in modelo.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist, mejor = {'f1_train': [], 'f1_val': []}, {'f1': -1.0}
    for ep in range(1, epochs + 1):
        t0 = time.time()
        f1_tr = _epoca(modelo, ld_tr, criterio, opt)
        f1_va = _epoca(modelo, ld_va, criterio)
        sched.step()
        hist['f1_train'].append(f1_tr)
        hist['f1_val'].append(f1_va)
        if f1_va > mejor['f1']:
            mejor = {'f1': f1_va, 'epoch': ep, 'estado': copy.deepcopy(modelo.state_dict())}
        print(f'{nombre} | época {ep:2d} | F1 macro train {f1_tr:.3f} val {f1_va:.3f} | {time.time() - t0:.0f} s')
    modelo.load_state_dict(mejor['estado'])
    hist.update(mejor_epoch=mejor['epoch'], mejor_f1_val=mejor['f1'])
    torch.save(modelo.state_dict(), DIR_MODELOS / ruta.name)
    (DIR_MODELOS / ruta_hist.name).write_text(json.dumps(hist))
    return modelo.eval()


@torch.no_grad()
def predecir(modelo, ds):
    """Devuelve clases reales, predichas y probabilidades de un Dataset."""
    modelo.eval()
    probs = torch.cat([torch.softmax(modelo(x.to(DEVICE)), 1).cpu() for x, _ in DataLoader(ds, batch_size=64)]).numpy()
    return np.array([ds.datos.registros[i]['clase'] for i in ds.indices]), probs.argmax(1), probs


def metricas(y, pred):
    """F1 macro (6 clases), alerta sana/enferma y acierto ±1 nivel en hojas con roya."""
    y_bin, p_bin = (y != 0).astype(int), (pred != 0).astype(int)
    roya = y >= 2
    return {
        'accuracy': accuracy_score(y, pred),
        'f1_macro': f1_score(y, pred, average='macro', labels=range(len(CLASES)), zero_division=0),
        'f1_enferma': f1_score(y_bin, p_bin, zero_division=0),
        'recall_enferma': recall_score(y_bin, p_bin, zero_division=0),
        'roya_nivel_pm1': float(np.mean((pred[roya] >= 2) & (np.abs(pred[roya] - y[roya]) <= 1))) if roya.any() else float('nan'),
    }


def evaluar_clasificador(modelo, datos):
    """Test con el recorte anotado y de punta a punta (recorte del segmentador), junto a las líneas base del perfil."""
    y, pred_gt, _ = predecir(modelo, HojasAlineadas(datos, datos.test, 'hoja'))
    _, pred, prob = predecir(modelo, HojasAlineadas(datos, datos.test, 'hoja_seg'))
    perfil = json.loads((DIR_RES / 'metricas.json').read_text())
    base = lambda clave: {k: perfil[clave][k] for k in ('accuracy', 'f1_macro', 'f1_enferma', 'recall_enferma')}
    limpio = ~datos.test_con_copia
    res = {
        'perfil_A_foto_completa': base('A_imagen_completa'),     # misma entrada que nuestro sistema: solo la foto
        'perfil_B_recorte_anotado': base('B_recorte_hoja'),      # usa la hoja recortada a mano
        'final_recorte_anotado': metricas(y, pred_gt),
        'final_punta_a_punta': metricas(y, pred),
        'final_punta_a_punta_sin_duplicados': metricas(y[limpio], pred[limpio]),
    }
    cols = list(res['final_punta_a_punta'])
    print(f'{"test":36s}' + ''.join(f'{k:>16s}' for k in cols))
    for nombre, m in res.items():
        print(f'{nombre:36s}' + ''.join(f'{m.get(k, float("nan")):16.3f}' for k in cols))
    print('\nDe punta a punta, por clase:\n' + classification_report(
        y, pred, labels=range(len(CLASES)), target_names=NOMBRES, digits=3, zero_division=0))
    return res, SimpleNamespace(y=y, pred=pred, prob=prob)


def matriz_confusion(y, pred, titulo, archivo=None):
    cm = confusion_matrix(y, pred, labels=range(len(CLASES)))
    cm_fila = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm_fila, cmap=CMAP_AZUL, vmin=0, vmax=1)
    for i in range(len(CLASES)):
        for j in range(len(CLASES)):
            ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=8, color='white' if cm_fila[i, j] > 0.55 else '#0b0b0b')
    ax.set_xticks(range(len(CLASES)), NOMBRES, rotation=45, ha='right')
    ax.set_yticks(range(len(CLASES)), NOMBRES)
    ax.set_xlabel('Predicción')
    ax.set_ylabel('Real')
    ax.set_title(titulo, loc='left', fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    if archivo:
        fig.savefig(DIR_FIG / archivo)
    plt.show()


# =====================================================================================
# 5. Severidad: % del área de la hoja con síntomas
# =====================================================================================
def porcentaje_sintomas(hoja, hoja_mascara):
    """% de la hoja con manchas amarillo-anaranjadas o necrosis oscura (umbral HSV dentro de la máscara)."""
    m = cv2.erode((np.array(hoja_mascara) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # sin el borde
    hsv = cv2.cvtColor(np.array(hoja), cv2.COLOR_RGB2HSV).astype(int)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]           # OpenCV: tono 0–180
    roya = (h < 33) & (s > 60) & (v > 40)                      # amarillo-naranja
    necrosis = (v < 60) & (s > 40)                             # tejido oscuro
    sintomas = m & (roya | necrosis)
    return 100 * sintomas.sum() / max(m.sum(), 1), sintomas


def analizar_severidad(datos, pred_cnn):
    """Compara el % de síntomas con el nivel anotado y con la escala OIRSA (1–5, 6–20, 21–50, >50 %)."""
    pct = np.array([porcentaje_sintomas(Image.open(ruta_base('hoja', r['archivo'])),
                                        Image.open(ruta_base('hoja_mascara', r['archivo'], '.png')))[0] for r in datos.registros])
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.boxplot([pct[datos.etiquetas == c] for c in range(len(CLASES))], tick_labels=NOMBRES, showfliers=False, widths=0.5,
               medianprops={'color': NARANJA, 'linewidth': 2}, boxprops={'color': GRIS}, whiskerprops={'color': GRIS},
               capprops={'color': GRIS})
    for x0, x1, y0, y1 in [(2.6, 3.4, 1, 5), (3.6, 4.4, 6, 20), (4.6, 5.4, 21, 50), (5.6, 6.4, 50, 100)]:
        ax.fill_between([x0, x1], y0, min(y1, 80), color=AZUL, alpha=0.12, linewidth=0)
    ax.set_ylim(0, 80)
    ax.set_ylabel('% del área con síntomas (HSV)')
    ax.set_title('Área con síntomas (HSV) por clase\nfranjas azules = rango OIRSA de cada nivel', loc='left')
    ax.tick_params(axis='x', labelrotation=30)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    fig.savefig(DIR_FIG / 'final_severidad_hsv.png')
    plt.show()

    nivel = lambda p, umbrales: 2 + np.searchsorted(umbrales, p, side='right')   # 2 = roya 1 … 5 = roya 4
    roya_tr = datos.train[datos.etiquetas[datos.train] >= 2]
    roya_te = datos.test[datos.etiquetas[datos.test] >= 2]
    y_te = datos.etiquetas[roya_te]
    rho, pval = spearmanr(pct[roya_te], y_te)
    cand = np.unique(np.percentile(pct[roya_tr], np.arange(2, 99, 2)))
    mejores = max(((a, b, c) for a in cand for b in cand if b > a for c in cand if c > b),
                  key=lambda u: accuracy_score(datos.etiquetas[roya_tr], nivel(pct[roya_tr], u)))
    ajustado = nivel(pct[roya_te], mejores)
    cnn = pred_cnn[np.isin(datos.test, roya_te)]
    sev = {
        'spearman_rho': float(rho),
        'umbrales_ajustados_pct': [float(u) for u in mejores],
        'acc_oirsa_hsv': accuracy_score(y_te, nivel(pct[roya_te], [5, 20, 50])),
        'acc_umbral_ajustado_hsv': accuracy_score(y_te, ajustado),
        'pm1_umbral_ajustado_hsv': float(np.mean(np.abs(ajustado - y_te) <= 1)),
        'acc_cnn': accuracy_score(y_te, cnn),
        'pm1_cnn': float(np.mean((cnn >= 2) & (np.abs(cnn - y_te) <= 1))),
    }
    print(f'Spearman (% síntomas vs nivel de roya, test): rho = {rho:.2f} (p = {pval:.2g})')
    print(f'Nivel de roya en test · HSV con umbrales OIRSA: {sev["acc_oirsa_hsv"]:.2f} | HSV con umbrales ajustados '
          f'{np.round(mejores, 1).tolist()}: {sev["acc_umbral_ajustado_hsv"]:.2f} | CNN: {sev["acc_cnn"]:.2f}')
    return sev


# =====================================================================================
# 6. Dron: figuras y experimento
# =====================================================================================
def tabla_gsd(datos, alturas):
    largo = float(np.median(datos.largos_mm))
    print(f'{"altura (m)":>10s} {"GSD (mm/px)":>12s} {"largo de la hoja (px)":>22s}')
    for h in alturas:
        print(f'{h:10.0f} {gsd_mm(h):12.2f} {largo / gsd_mm(h):22.0f}')
    return largo / TAM_HOJA[0] * 36.5 / 10      # altura equivalente a la entrada de 384 px


def figura_dron(datos, alturas):
    """La misma hoja vista por el celular y por un dron a distintas alturas."""
    cand = [i for i in datos.test if datos.etiquetas[i] == 3 and datos.lados[i] == 'haz'] or list(datos.test)
    hoja = Image.open(ruta_base('hoja', datos.registros[cand[0]]['archivo'])).convert('RGB')
    n_col = math.ceil((len(alturas) + 1) / 2)
    fig, axs = plt.subplots(2, n_col, figsize=(9, 3.1))
    axs = axs.flatten()
    axs[0].imshow(hoja.resize(TAM_HOJA))
    axs[0].set_title(f'celular\n{MM_POR_PX:.1f} mm/px · hoja de {hoja.size[0]}×{hoja.size[1]} px', fontsize=9)
    for ax, h in zip(axs[1:], alturas):
        d = simular_dron(hoja, h, np.random.default_rng(0))
        ax.imshow(d.resize(TAM_HOJA, Image.NEAREST))
        ax.set_title(f'dron a {h} m\n{gsd_mm(h):.1f} mm/px · hoja de {d.size[0]}×{d.size[1]} px', fontsize=9)
    for ax in axs:
        ax.axis('off')
    plt.tight_layout()
    fig.savefig(DIR_FIG / 'final_dron_simulacion.png')
    plt.show()


def experimento_dron(datos, modelo_celular, modelo_multi, alturas, epochs=8):
    """Compara en cada altura: sin adaptar (modelo de celular), consistente (entrenado a esa altura) y multialtura."""
    test_haz = datos.test[datos.lados[datos.test] == 'haz']
    dron = {'altura': list(alturas)}
    for h in alturas:
        modelo_h = obtener_clasificador(f'clasificador_dron_{h}m', datos, epochs=epochs, altura=h)
        for clave, modelo in (('sin_adaptar', modelo_celular), ('consistente', modelo_h), ('multialtura', modelo_multi)):
            for sufijo, indices in (('', datos.test), ('_haz', test_haz)):
                y, pred, _ = predecir(modelo, HojasAlineadas(datos, indices, altura=h))
                dron.setdefault(clave + sufijo, []).append(metricas(y, pred))
        print(f'{h:>3} m | F1 macro: sin adaptar {dron["sin_adaptar"][-1]["f1_macro"]:.3f} · consistente '
              f'{dron["consistente"][-1]["f1_macro"]:.3f} · multialtura {dron["multialtura"][-1]["f1_macro"]:.3f}'
              f' | F1 enferma (haz) multialtura {dron["multialtura_haz"][-1]["f1_enferma"]:.3f}')
    for sufijo, indices in (('', datos.test), ('_haz', test_haz)):
        y, pred, _ = predecir(modelo_celular, HojasAlineadas(datos, indices))
        dron['celular' + sufijo] = metricas(y, pred)
    return dron


def figura_dron_curvas(dron):
    alturas = dron['altura']
    fig, axs = plt.subplots(1, 2, figsize=(9, 3), sharex=True)
    series = [('sin_adaptar', 'sin adaptar (entrenado con celular)', GRIS, ':'),
              ('consistente', 'consistente (entrenado a esa altura)', AZUL, '-'),
              ('multialtura', 'multialtura (un solo modelo)', NARANJA, '-')]
    for ax, (metrica, titulo) in zip(axs, [('f1_macro', 'F1 macro · 6 clases (test)'),
                                           ('f1_enferma', 'F1 sana/enferma · solo haz (test)')]):
        sufijo = '' if metrica == 'f1_macro' else '_haz'
        ref = dron['celular' + sufijo][metrica]
        ax.axhline(ref, color='#c3c2b7', linewidth=1)
        ax.text(alturas[-1], ref, ' celular', va='center', fontsize=7, color='#52514e')
        for clave, etiqueta, color, estilo in series:
            ax.plot(alturas, [m[metrica] for m in dron[clave + sufijo]], color=color, linewidth=2, linestyle=estilo,
                    marker='o', markersize=4, label=etiqueta)
        ax.set_xscale('log')
        ax.set_xticks(alturas, [str(h) for h in alturas])
        ax.minorticks_off()
        ax.set_xlabel('Altura del dron sobre la hoja (m)')
        ax.set_title(titulo, loc='left')
        ax.set_ylim(0, 1)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    axs[1].legend(frameon=False, fontsize=8, loc='lower left')
    plt.tight_layout()
    fig.savefig(DIR_FIG / 'final_dron_curvas.png')
    plt.show()


# =====================================================================================
# 7. Demo
# =====================================================================================
ultimo = {}   # imágenes intermedias del último diagnóstico (para el video)


def diagnosticar(ruta_foto, segmentador, clasificador, altura=None, mostrar=True, guardar=None):
    """Foto de una hoja → clase, probabilidad y % del área con síntomas. Con `altura`, simula un dron."""
    im, _ = abrir_reducida(ruta_foto)                       # 1. escala conocida
    mascara = segmentar(segmentador, im)                    # 2. encontrar la hoja
    hoja, hoja_m = alinear(im, mascara)                     # 3. alinearla
    entrada = simular_dron(hoja, altura, np.random.default_rng(0)) if altura else hoja
    x = transform_eval(entrada.resize(TAM_HOJA, Image.BILINEAR)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        prob = torch.softmax(clasificador(x), 1)[0].cpu().numpy()   # 4. clasificar
    pct, sintomas = porcentaje_sintomas(hoja, hoja_m)        # 5. severidad
    salida = {'clase': NOMBRES[int(prob.argmax())], 'probabilidad': float(prob.max()),
              'estado': 'sana' if prob.argmax() == 0 else 'enferma', 'pct_sintomas': float(pct),
              'probabilidades': {n: round(float(p), 3) for n, p in zip(NOMBRES, prob)}}
    ultimo.update(entrada=im, mascara=mascara, hoja=hoja, sintomas=sintomas, vista_dron=entrada if altura else None)
    if mostrar:
        _figura_diagnostico(salida, altura, guardar)
    return salida


def demo_ejemplos(carpeta, segmentador, clasificador, guardar=None):
    """Diagnostica las fotos de `carpeta` y las compara con su clase real (clases_reales.csv)."""
    with open(Path(carpeta) / 'clases_reales.csv', encoding='utf-8') as f:
        filas = list(csv.DictReader(f))
    n_fil = math.ceil(len(filas) / 4)
    fig, axs = plt.subplots(n_fil, 4, figsize=(12, 2.25 * n_fil))
    aciertos = 0
    for ax, fila in zip(axs.flatten(), filas):
        s = diagnosticar(Path(carpeta) / fila['archivo'], segmentador, clasificador, mostrar=False)
        bien = s['clase'] == fila['clase_real']
        aciertos += bien
        ax.imshow(ultimo['entrada'])
        ax.contour(np.array(ultimo['mascara']) > 0, levels=[0.5], colors='#ffd400', linewidths=1.2)
        ax.set_title(f'{fila["archivo"]} · real: {fila["clase_real"]}\n'
                     f'{"ACIERTO" if bien else "ERROR"}: {s["clase"]} ({s["probabilidad"]:.0%})',
                     fontsize=9, color='#0f7a52' if bien else '#c2410c')
        ax.axis('off')
    plt.tight_layout()
    if guardar:
        fig.savefig(DIR_FIG / guardar)
    plt.show()
    print(f'Aciertos: {aciertos} de {len(filas)} (los ejemplos incluyen errores a propósito)')


def foto_de_test(datos, archivo=None):
    """Ruta y clase real de una foto de test; sin `archivo`, elige una al azar."""
    fotos = {datos.registros[i]['archivo']: datos.registros[i] for i in datos.test}
    assert archivo is None or archivo in fotos, f'{archivo} no está en el conjunto de test'
    r = fotos[archivo or random.SystemRandom().choice(list(fotos))]
    print(f'{r["archivo"]} · planta {r["planta"]} (test) · clase real: {NOMBRES[r["clase"]]}')
    return DIR_DATOS / 'Photos' / r['archivo']


def evaluar_en_vivo(datos, segmentador, clasificador):
    """Repite la evaluación de punta a punta con las fotos de test y la compara con lo reportado en el informe."""
    t0 = time.time()
    evaluar_segmentacion(segmentador, datos)
    y, pred, _ = predecir(clasificador, HojasAlineadas(datos, datos.test, 'hoja_seg'))
    vivo, informe = metricas(y, pred), json.loads((DIR_RES / 'metricas_final.json').read_text(encoding='utf-8'))
    print(f'\n{"métrica":28s}{"en vivo":>9s}{"informe":>9s}{"perfil A":>10s}')
    for clave, nombre in (('f1_macro', 'F1 macro (6 clases)'), ('accuracy', 'Accuracy (6 clases)'),
                          ('recall_enferma', 'Recall de hojas enfermas'), ('f1_enferma', 'F1 sana / enferma')):
        print(f'{nombre:28s}{vivo[clave]:9.3f}{informe["final_punta_a_punta"][clave]:9.3f}{informe["perfil_A_foto_completa"][clave]:10.3f}')
    print(f'\nHojas enfermas detectadas: {np.sum((y > 0) & (pred > 0))} de {np.sum(y > 0)} | '
          f'falsas alarmas: {np.sum((y == 0) & (pred > 0))} de {np.sum(y == 0)} sanas')
    print(f'{len(y)} fotos de plantas no vistas en {time.time() - t0:.0f} s')


def _figura_diagnostico(salida, altura, guardar):
    im, mascara, hoja, sintomas = ultimo['entrada'], ultimo['mascara'], ultimo['hoja'], ultimo['sintomas']
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.6), gridspec_kw={'width_ratios': [1.3, 1.5, 1]})
    axs[0].imshow(im)
    cs, _ = cv2.findContours((np.array(mascara) > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        axs[0].plot(c[:, 0, 0], c[:, 0, 1], color='#ffd400', linewidth=1.2)
    axs[0].set_title('Entrada + hoja segmentada', fontsize=8)
    if altura:
        vista = ultimo['vista_dron']
        axs[1].imshow(vista.resize(TAM_HOJA, Image.NEAREST))
        axs[1].set_title(f'Hoja vista por un dron a {altura} m ({vista.size[0]}×{vista.size[1]} px)', fontsize=8)
    else:
        vista = np.array(hoja).copy()
        vista[sintomas] = (0.4 * vista[sintomas] + [153, 0, 153]).astype(np.uint8)
        axs[1].imshow(vista)
        axs[1].set_title(f'Hoja alineada · síntomas (magenta) ≈ {salida["pct_sintomas"]:.1f} % del área', fontsize=8)
    prob = list(salida['probabilidades'].values())
    colores = [AQUA if n == 'Sana' else (NARANJA if n == salida['clase'] else '#c3c2b7') for n in NOMBRES]
    axs[2].barh(NOMBRES[::-1], prob[::-1], color=colores[::-1], height=0.6)
    axs[2].set_xlim(0, 1)
    axs[2].set_title(f'Diagnóstico: {salida["clase"]} ({salida["probabilidad"]:.0%})', fontsize=8, loc='left')
    axs[2].xaxis.grid(True)
    axs[2].set_axisbelow(True)
    for ax in axs[:2]:
        ax.axis('off')
    plt.tight_layout()
    if guardar:
        fig.savefig(DIR_FIG / guardar)
    plt.show()


# =====================================================================================
# 8. Archivos para el informe y el video
# =====================================================================================
def elegir_ejemplo(datos, e2e):
    """Hoja de roya 2 o 3 (haz) de test que el sistema clasifica bien con la mayor confianza."""
    cand = [k for k, i in enumerate(datos.test)
            if datos.etiquetas[i] in (3, 4) and datos.lados[i] == 'haz' and e2e.pred[k] == datos.etiquetas[i]]
    k = max(cand, key=lambda k: e2e.prob[k].max()) if cand else 0
    r = datos.registros[datos.test[k]]
    print(f'Ejemplo: {r["archivo"]} · clase real {NOMBRES[r["clase"]]} · planta {r["planta"]} (test)')
    return DIR_DATOS / 'Photos' / r['archivo'], NOMBRES[r['clase']]


def material_video(foto, clase_real, segmentador, clasificador, modelo_dron):
    """Guarda las imágenes intermedias del ejemplo para el video (entrada, máscara, síntomas, vista de dron)."""
    carpeta = DIR_FIG / 'video'
    carpeta.mkdir(exist_ok=True)
    salida = diagnosticar(foto, segmentador, clasificador, mostrar=False)
    salida.update(archivo=Path(foto).name, clase_real=clase_real)
    ultimo['entrada'].save(carpeta / 'entrada.jpg', quality=92)
    ultimo['mascara'].save(carpeta / 'mascara.png')
    vista = np.array(ultimo['hoja']).copy()
    vista[ultimo['sintomas']] = (0.4 * vista[ultimo['sintomas']] + [153, 0, 153]).astype(np.uint8)
    Image.fromarray(vista).save(carpeta / 'hoja_sintomas.jpg', quality=92)
    dron = diagnosticar(foto, segmentador, modelo_dron, altura=6, mostrar=False)
    salida['dron_6m'] = {c: v for c, v in dron.items() if c != 'pct_sintomas'}
    ultimo['vista_dron'].save(carpeta / 'hoja_dron_6m.png')
    (carpeta / 'diagnostico.json').write_text(json.dumps(salida, indent=1, ensure_ascii=False), encoding='utf-8')
    print('Material del video guardado en', carpeta)


def guardar_resultados(resultados, copiar_modelos=('segmentador_lraspp.pt', 'clasificador_hoja.pt', 'clasificador_dron_multialtura.pt')):
    """Escribe resultados/metricas_final.json y copia los modelos de la demo (y su historial) a ./modelos."""
    def a_json(o):
        if isinstance(o, dict):
            return {k: a_json(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [a_json(v) for v in o]
        return o.item() if isinstance(o, (np.floating, np.integer)) else o
    (DIR_RES / 'metricas_final.json').write_text(json.dumps(a_json(resultados), indent=1, ensure_ascii=False), encoding='utf-8')
    Path('modelos').mkdir(exist_ok=True)
    for nombre in copiar_modelos:
        for origen in (DIR_MODELOS / nombre, DIR_MODELOS / nombre.replace('.pt', '_hist.json')):
            if origen.exists():
                shutil.copy(origen, Path('modelos') / origen.name)
    print('Guardado resultados/metricas_final.json y', len(copiar_modelos), 'modelos en ./modelos')
