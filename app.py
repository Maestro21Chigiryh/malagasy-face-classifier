import os
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from flask import Flask, request, render_template, url_for, flash, redirect, Response
from werkzeug.utils import secure_filename

# --- 1. Initialisation de l'application Flask ---
app = Flask(__name__)
app.secret_key = "super_secret_key_pour_la_securite" 

# --- 2. Constantes et Configuration ---
MODEL_PATH = "malgache2.h5"
UPLOAD_FOLDER = 'static/uploads/'
RESULT_FOLDER = 'static/results/'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

IMG_SIZE = (48, 48)
LABELS = {0: "Non Malgache", 1: "Malgache"}
COLORS = {0: (0, 0, 255), 1: (0, 255, 0)} # BGR: Rouge pour Non Malgache, Vert pour Malgache

# --- Configuration des dossiers pour Flask ---
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# --- 3. Chargement du modèle et de MediaPipe (une seule fois au démarrage) ---
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Modèle TensorFlow chargé avec succès.")
except Exception as e:
    print(f"ERREUR CRITIQUE: Impossible de charger le modèle '{MODEL_PATH}'. L'application ne pourra pas prédire. Erreur: {e}")
    model = None

# Initialisation de MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.7)
print("Détecteur de visage MediaPipe initialisé.")


def predict_on_frame(image):
    """
    Applique la détection de visage et la classification sur une seule image (frame).
    Retourne l'image annotée avec les résultats.
    """
    if not model:
        raise RuntimeError("Le modèle n'a pas été chargé. Impossible de prédire.")

    output_image = image.copy()
    # Conversion en RGB pour MediaPipe
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_detection.process(image_rgb)
    
    img_height, img_width, _ = image.shape

    if results.detections:
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            x, y, w, h = int(bboxC.xmin * img_width), int(bboxC.ymin * img_height), \
                         int(bboxC.width * img_width), int(bboxC.height * img_height)
            
            # S'assurer que les coordonnées sont valides
            x, y = max(0, x), max(0, y)
            
            # Extraire le visage (Region of Interest)
            face_roi = image[y:y+h, x:x+w]

            if face_roi.size == 0:
                continue

            # Prétraitement pour le modèle
            resized_face = cv2.resize(face_roi, IMG_SIZE)
            normalized_face = resized_face.astype('float32') / 255.0
            input_face = np.expand_dims(normalized_face, axis=0)
            
            # Prédiction avec le modèle
            # 'verbose=0' pour ne pas polluer la console lors du streaming
            prediction = model.predict(input_face, verbose=0)[0][0]
            
            confidence = prediction if prediction > 0.5 else 1 - prediction
            label_id = 1 if prediction > 0.5 else 0
            label_text = LABELS[label_id]
            
            # Dessiner les résultats sur l'image
            color = COLORS[label_id]
            cv2.rectangle(output_image, (x, y), (x+w, y+h), color, 2)
            text = f"{label_text} ({confidence:.1%})"
            cv2.putText(output_image, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    else:
        # Afficher un message si aucun visage n'est détecté
        cv2.putText(output_image, "Cherche visage...", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    
    return output_image



@app.route('/')
def home():
    """Affiche la page d'accueil avec les choix de mode."""
    return render_template('home.html')

@app.route('/predict_photo', methods=['GET', 'POST'])
def predict_photo():
    """Gère l'upload de fichier et la prédiction sur une image statique."""
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('Aucun fichier sélectionné')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('Aucun fichier sélectionné')
            return redirect(request.url)
            
        if file and '.' in file.filename and file.filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS:
            filename = secure_filename(file.filename)
            upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(upload_path)
            
            try:
                image = cv2.imread(upload_path)
                result_image_data = predict_on_frame(image)
                
                result_filename = f"result_{filename}"
                result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
                cv2.imwrite(result_path, result_image_data)
                
                return render_template('index.html', 
                                       original_image=filename, 
                                       result_image=result_filename)
            except Exception as e:
                flash(f"Une erreur est survenue pendant la prédiction : {e}")
                return redirect(request.url)

    return render_template('index.html', original_image=None, result_image=None)


def generate_frames():
    """
    Générateur qui capture la vidéo de la webcam, traite chaque frame 
    et la renvoie pour le streaming.
    """
    camera = cv2.VideoCapture(0) 
    if not camera.isOpened():
        print("Erreur: Impossible d'accéder à la webcam.")
        # On pourrait yield une image d'erreur ici si on le souhaitait
        return

    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            # Appliquer la prédiction sur la frame capturée
            processed_frame = predict_on_frame(frame)

            # Encoder la frame en JPEG pour la transmission web
            ret, buffer = cv2.imencode('.jpg', processed_frame)
            if not ret:
                continue
            
            frame_bytes = buffer.tobytes()
            
            # Renvoyer la frame au format MJPEG pour le streaming
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    camera.release()

@app.route('/live')
def live():
    """Affiche la page HTML pour la prédiction en direct."""
    return render_template('live.html')

@app.route('/video_feed')
def video_feed():
    """Route qui fournit le flux vidéo traité en continu."""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# --- 6. Lancement de l'application ---
if __name__ == '__main__':
    # 'debug=True' est utile pour le développement, mais doit être désactivé en production.
    # 'host=0.0.0.0' rend le serveur accessible sur votre réseau local.
    app.run(host='0.0.0.0', port=5000, debug=True)