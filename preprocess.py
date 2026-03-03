import cv2
import os
import numpy as np
import mediapipe as mp

# --- Constantes ---
SOURCE_DIR = "zahgasy"
PROCESSED_DIR = "processed_dataset"
IMG_SIZE = (48, 48)

# Initialisation de MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection

def preprocess_dataset():
    """
    Détecte les visages avec MediaPipe, les recadre,
    les redimensionne et les sauvegarde dans un nouveau dossier.
    """
    # Configuration du détecteur de visage MediaPipe
    # min_detection_confidence: seuil de confiance pour considérer une détection comme valide.
    face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

    print("Début du prétraitement avec MediaPipe...")

    if not os.path.exists(PROCESSED_DIR):
        os.makedirs(PROCESSED_DIR)

    for category in os.listdir(SOURCE_DIR):
        source_path = os.path.join(SOURCE_DIR, category)
        processed_path = os.path.join(PROCESSED_DIR, category)

        if os.path.isdir(source_path) and category != 'images_test':
            if not os.path.exists(processed_path):
                os.makedirs(processed_path)
            
            print(f"Traitement de la catégorie : {category}")
            
            image_count = 0
            for img_name in os.listdir(source_path):
                img_path = os.path.join(source_path, img_name)
                try:
                    image = cv2.imread(img_path)
                    if image is None:
                        print(f"  - Attention : Impossible de lire l'image {img_name}")
                        continue
                    
                    # MediaPipe travaille avec des images RGB, OpenCV lit en BGR
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    
                    # Lancer la détection
                    results = face_detection.process(image_rgb)
                    
                    if not results.detections:
                        print(f"  - Attention : Aucun visage détecté dans {img_name}")
                        continue

                    img_height, img_width, _ = image.shape
                    
                    for i, detection in enumerate(results.detections):
                        # Extraire les coordonnées de la boîte englobante (bounding box)
                        bboxC = detection.location_data.relative_bounding_box
                        bbox = int(bboxC.xmin * img_width), int(bboxC.ymin * img_height), \
                               int(bboxC.width * img_width), int(bboxC.height * img_height)
                        
                        # S'assurer que les coordonnées sont valides
                        x, y, w, h = bbox
                        x, y = max(0, x), max(0, y)

                        face_roi = image[y:y+h, x:x+w]
                        
                        # Si le recadrage est vide (cas rare), on l'ignore
                        if face_roi.size == 0:
                            continue

                        resized_face = cv2.resize(face_roi, IMG_SIZE)
                        
                        new_filename = f"{os.path.splitext(img_name)[0]}_face_{i}.jpg"
                        save_path = os.path.join(processed_path, new_filename)
                        cv2.imwrite(save_path, resized_face)
                        image_count += 1

                except Exception as e:
                    print(f"  - Erreur lors du traitement de {img_name} : {e}")

            print(f"  -> {image_count} visages extraits pour la catégorie '{category}'.")

    # Libérer les ressources de MediaPipe
    face_detection.close()
    print("\nPrétraitement terminé !")

if __name__ == "__main__":
    # IMPORTANT : Supprimez l'ancien dossier processed_dataset pour repartir sur une base saine
    if os.path.exists(PROCESSED_DIR):
        import shutil
        print(f"Suppression de l'ancien dossier '{PROCESSED_DIR}'...")
        shutil.rmtree(PROCESSED_DIR)
        print("Dossier supprimé.")
    
    preprocess_dataset()