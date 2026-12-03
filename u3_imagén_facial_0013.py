import cv2
import numpy as np
import os
import math

# Meredith Aguirre NC = 0013

# Crear carpeta de resultados
os.makedirs("resultados", exist_ok=True)

# 1. Cargar imagen
img = cv2.imread("Frida-Kahlo-0013.jpg")
if img is None:
    print("Error: No se pudo cargar V.jpg")
    exit()

cv2.imshow("1. Imagen original", img)
cv2.imwrite("resultados/Original.jpg", img)

# 2. Convertir a escala de grises
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imshow("2. Escala de grises", gray)
cv2.imwrite("resultados/Grises.jpg", gray)

# 3. Detectar rostro y ojos
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5
)

# Si no detecta un rostro humano (como pasa con la tortuga), crea una región central por defecto
if len(faces) == 0:
    print("No se detectaron rostros automáticamente. Usando región central de respaldo.")
    h_img, w_img = img.shape[:2]
    x = int(w_img * 0.25)
    y = int(h_img * 0.25)
    w = int(w_img * 0.50)
    h = int(h_img * 0.50)
else:
    (x, y, w, h) = faces[0]

# Dibujar rectángulo del rostro
face_img = img.copy()
cv2.rectangle(face_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
cv2.imshow("3. Rostro detectado", face_img)
cv2.imwrite("resultados/Rostro.jpg", face_img)

# Detectar ojos dentro del rostro
roi_gray = gray[y:y+h, x:x+w]
eyes = eye_cascade.detectMultiScale(
    roi_gray,
    scaleFactor=1.1,
    minNeighbors=5
)

# Dibujar cuadros en los ojos
eyes_img = img.copy()
for (ex, ey, ew, eh) in eyes:
    cv2.rectangle(
        eyes_img,
        (x + ex, y + ey),
        (x + ex + ew, y + ey + eh),
        (255, 0, 0),
        2
    )
cv2.imshow("4. Deteccion de ojos", eyes_img)
cv2.imwrite("resultados/Ojos.jpg", eyes_img)

# 4. Imagen con rostro y ojos detectados
face_eyes_img = img.copy()
cv2.rectangle(face_eyes_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
for (ex, ey, ew, eh) in eyes:
    cv2.rectangle(
        face_eyes_img,
        (x + ex, y + ey),
        (x + ex + ew, y + ey + eh),
        (255, 255, 255),
        2
    )
cv2.imshow("5. Rostro y ojos detectados", face_eyes_img)
cv2.imwrite("resultados/Rostro_y_ojos.jpg", face_eyes_img)

# 5. Enderezar imagen usando los ojos
if len(eyes) >= 2:
    eyes = sorted(eyes, key=lambda e: e[0])
    eye1 = eyes[0]
    eye2 = eyes[1]

    x1 = eye1[0] + eye1[2] / 2
    y1 = eye1[1] + eye1[3] / 2
    x2 = eye2[0] + eye2[2] / 2
    y2 = eye2[1] + eye2[3] / 2

    angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
    rows, cols = img.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
    rotated = cv2.warpAffine(img, M, (cols, rows))
else:
    print("No se encontraron suficientes ojos para rotar. Se conserva la imagen original.")
    rotated = img.copy()

cv2.imshow("6. Imagen enderezada", rotated)
cv2.imwrite("resultados/Enderezada.jpg", rotated)

# 6. Detectar nuevamente el rostro en imagen enderezada
rotated_gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
rotated_faces = face_cascade.detectMultiScale(
    rotated_gray,
    scaleFactor=1.1,
    minNeighbors=5
)

face_boxes = rotated.copy()
if len(rotated_faces) > 0:
    (rx, ry, rw, rh) = rotated_faces[0]
else:
    # Usa las mismas coordenadas de respaldo si no detecta rostro
    (rx, ry, rw, rh) = (x, y, w, h)

# CUADRO 1: Rectángulo exterior
cv2.rectangle(face_boxes, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)

# CUADRO 2: Rectángulo interior
margin_x = int(rw * 0.10)
margin_y = int(rh * 0.10)
cv2.rectangle(
    face_boxes,
    (rx + margin_x, ry + margin_y),
    (rx + rw - margin_x, ry + rh - margin_y),
    (0, 255, 0),
    2
)

cv2.imshow("7. Imagen enderezada con dos cuadros", face_boxes)
cv2.imwrite("resultados/Enderezada_dos_cuadros.jpg", face_boxes)

# 7. Recortar rostro con margen
padding = 10
x_start = max(0, rx - padding)
y_start = max(0, ry - padding)
x_end = min(rotated.shape[1], rx + rw + padding)
y_end = min(rotated.shape[0], ry + rh + padding)

crop = rotated[y_start:y_end, x_start:x_end]
cv2.imshow("8. Rostro recortado", crop)
cv2.imwrite("resultados/Recortada.jpg", crop)

# 8. Redimensionar imagen
resized = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_AREA)
cv2.imshow("9. Imagen redimensionada", resized)
cv2.imwrite("resultados/Redimensionada.jpg", resized)

# 9. Normalizar imagen
normalized = cv2.normalize(resized, None, 0, 255, cv2.NORM_MINMAX)
cv2.imshow("10. Imagen normalizada", normalized)
cv2.imwrite("resultados/Normalizada.jpg", normalized)

# 10. Aplicar filtro verde (sobre la imagen normalizada)
green = normalized.copy()
green[:, :, 0] = 0  # Eliminar azul
green[:, :, 2] = 0  # Eliminar rojo
cv2.imshow("11. Imagen con filtro verde", green)
cv2.imwrite("resultados/Canal_verde.jpg", green)

# 11. Aplicar filtro rojo (sobre la imagen normalizada)
red = normalized.copy()
red[:, :, 0] = 0  # Eliminar azul
red[:, :, 1] = 0  # Eliminar verde
cv2.imshow("12. Imagen con filtro rojo", red)
cv2.imwrite("resultados/Canal_rojo.jpg", red)

# 12. Aplicar filtro azul (sobre la imagen normalizada)
blue = normalized.copy()
blue[:, :, 1] = 0  # Eliminar verde
blue[:, :, 2] = 0  # Eliminar rojo
cv2.imshow("13. Imagen con filtro azul", blue)
cv2.imwrite("resultados/Canal_azul.jpg", blue)

# Mantener ventanas abiertas hasta presionar una tecla
cv2.waitKey(0)
cv2.destroyAllWindows()
print("Programa terminado.")
print("Meredith Aguirre NC = 0013")