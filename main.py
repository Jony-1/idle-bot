from time import sleep
import cv2
import os
import mss
import numpy as np
import pyautogui

# Configuración de seguridad
pyautogui.PAUSE = 0.1 # Pausa pequeña entre acciones para no saturar

# 1. Definir todas las rutas de templates a analizar
RUTAS_TEMPLATES = [
    "assets/moneda.png",
    "assets/enemic_bee.png",
    "assets/dash.png",
    "assets/box_brown.png",
    # Añade más rutas aquí: "assets/otro_objeto.png",
]

# 2. Cargar todos los templates (fuera del bucle, solo una vez)
templates = []
for ruta in RUTAS_TEMPLATES:
    if os.path.exists(ruta):
        img = cv2.imread(ruta)
        template_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        w, h = template_gray.shape[::-1]
        templates.append({"nombre": ruta, "template": template_gray, "w": w, "h": h})
        print(f"✅ Cargado: {ruta}")
    else:
        print(f"❌ No encontrado: {ruta}")

if not templates:
    print("❌ No hay ningún template cargado.")
    exit()

monitor = {"top": 50, "left": 70, "width": 700, "height": 400}

with mss.mss() as sct:
    while True:
        # --- PASO 1: CAPTURA ---
        screenshot = sct.grab(monitor)
        frame = np.array(screenshot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        
        # --- PASO 2: PROCESAMIENTO (Dentro del bucle) ---
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Colores distintos por template: moneda=rojo, abeja=verde, etc.
        colores = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 0)]
        
        # --- PASO 3 y 4: DETECCIÓN Y ANÁLISIS ---
        detectado_para_saltar = False
        detectado_para_dash = False
        duracion_salto = 0.15  # Salto corto por defecto
        
        # --- PASO 5: MOSTRAR VISIÓN (PRIMERO PARA EVITAR CONGELAMIENTO) ---
        cv2.imshow("Vision del Bot", frame)
        # El waitKey(1) es el que realmente "dibuja" la ventana en Windows
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # --- PASO 6: LÓGICA DE SENSORES AJUSTADA ---
        for i, t in enumerate(templates):
            res = cv2.matchTemplate(gray_frame, t["template"], cv2.TM_CCOEFF_NORMED)
            loc = np.where(res >= 0.7)
            
            for pt in zip(*loc[::-1]):
                # Dibujamos siempre
                cv2.rectangle(frame, pt, (pt[0] + t["w"], pt[1] + t["h"]), colores[i % len(colores)], 2)
                
                # Sensor para Monedas (Zona normal)
                if "moneda" in t["nombre"] and 100 < pt[0] < 250:
                    detectado_para_saltar = True
                    duracion_salto = 0.45 if pt[1] < 150 else 0.15

                # Sensor para Caja Marrón (Desde X=70 porque está pegada al suelo)
                if "box_brown" in t["nombre"] and 70 < pt[0] < 200:
                    detectado_para_saltar = True
                    duracion_salto = 0.2
                
                # Sensor para Abeja
                if "enemic_bee" in t["nombre"] and 100 < pt[0] < 250:
                    detectado_para_saltar = True
                    duracion_salto = 0.2

                if "dash" in t["nombre"]:
                    detectado_para_dash = True

        # --- PASO 7: EJECUCIÓN DE ACCIONES ---
        
        # El Dash ahora es un proceso rápido que no usa sleep
        if detectado_para_dash:
            pyautogui.press('d')

        if detectado_para_saltar:
            print(f"🚀 SALTO ({duracion_salto}s)")
            pyautogui.keyDown('space')
            sleep(duracion_salto)
            pyautogui.keyUp('space')
            # Refrescamos la ventana justo después del salto para que no se vea gris
            cv2.imshow("Vision del Bot", frame)
            cv2.waitKey(1)

        # Mostrar visión
        cv2.imshow("Vision del Bot", frame)

cv2.destroyAllWindows()