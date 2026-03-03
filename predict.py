import cv2
import numpy as np
import tensorflow as tf
import os
import mediapipe as mp

# --- Constantes ---
MODEL_PATH = "malgacheface.h5"
TEST_IMAGES_DIR = "zahgasy/images_test"
RESULTS_DIR = "results"
IMG_SIZE = (48, 48)
LABELS = {0: "Non Malgache", 1: "Malgache"}
COLORS = {0: (0, 0, 255), 1: (0, 255, 0)} # Rouge pour Non Malgache, Vert pour Malgache

# Initialisation de MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection

def predict_on_images():
    """
    Charge le modèle entraîné et l'applique aux images de test en utilisant MediaPipe pour la détection.
    """
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
    except Exception as e:
        print(f"Erreur lors du chargement du modèle '{MODEL_PATH}': {e}")
        return

    # Configuration du détecteur de visage MediaPipe
    face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.75)

    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)

    for img_name in os.listdir(TEST_IMAGES_DIR):
        img_path = os.path.join(TEST_IMAGES_DIR, img_name)
        
        image = cv2.imread(img_path)
        if image is None:
            continue
            
        output_image = image.copy()
        
        # Convertir en RGB pour MediaPipe
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        results = face_detection.process(image_rgb)
        
        print(f"\nAnalyse de l'image : {img_name}")
        
        if results.detections:
            print(f"  -> {len(results.detections)} visage(s) détecté(s)")
            
            img_height, img_width, _ = image.shape
            
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                x, y, w, h = int(bboxC.xmin * img_width), int(bboxC.ymin * img_height), \
                             int(bboxC.width * img_width), int(bboxC.height * img_height)
                
                x, y = max(0, x), max(0, y)
                
                face_roi = image[y:y+h, x:x+w]

                if face_roi.size == 0:
                    continue

                resized_face = cv2.resize(face_roi, IMG_SIZE)
                normalized_face = resized_face.astype('float32') / 255.0
                input_face = np.expand_dims(normalized_face, axis=0)
                
                prediction = model.predict(input_face)[0][0]
                
                confidence = prediction if prediction > 0.5 else 1 - prediction
                label_id = 1 if prediction > 0.5 else 0
                label_text = LABELS[label_id]
                
                print(f"  - Prédiction : {label_text} (Confiance : {confidence:.2f})")
                
                color = COLORS[label_id]
                cv2.rectangle(output_image, (x, y), (x+w, y+h), color, 2)
                text = f"{label_text} ({confidence:.2%})"
                cv2.putText(output_image, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        else:
            print("  -> Aucun visage détecté.")

        result_path = os.path.join(RESULTS_DIR, f"result_{img_name}")
        cv2.imwrite(result_path, output_image)
        
    face_detection.close()
    print(f"\nPrédictions terminées. Les résultats sont dans le dossier '{RESULTS_DIR}'.")

if __name__ == "__main__":
    predict_on_images()