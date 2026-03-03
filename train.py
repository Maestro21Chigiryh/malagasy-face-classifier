import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from model_builder import build_model
from tensorflow.keras.optimizers import Adam

# --- Constantes ---
PROCESSED_DIR = "dooone"
IMG_SIZE = (48, 48)
MODEL_SAVE_PATH = "malgacheface.h5"
EPOCHS = 50
BATCH_SIZE = 32

def load_data():
    """
    Charge les images et les étiquettes depuis le dossier prétraité.
    """
    images = []
    labels = []
    
    # Étiquettes : malgache -> 1, non_malgache -> 0
    label_map = {"malgache": 1, "non_malgache": 0}
    
    for category, label in label_map.items():
        category_path = os.path.join(PROCESSED_DIR, category)
        if not os.path.isdir(category_path):
            print(f"Le dossier '{category_path}' n'existe pas. Veuillez lancer preprocess.py d'abord.")
            return None, None
            
        for img_name in os.listdir(category_path):
            img_path = os.path.join(category_path, img_name)
            image = cv2.imread(img_path)
            # Normaliser les pixels entre 0 et 1
            image = image.astype('float32') / 255.0
            images.append(image)
            labels.append(label)
            
    return np.array(images), np.array(labels)

def plot_history(history):
    """
    Affiche les courbes d'exactitude et de perte pendant l'entraînement.
    """
    plt.style.use("ggplot")
    plt.figure(figsize=(12, 5))

    # Plot de l'exactitude
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='train_accuracy')
    plt.plot(history.history['val_accuracy'], label='val_accuracy')
    plt.title("Courbe d'Exactitude")
    plt.xlabel("Époques")
    plt.ylabel("Exactitude")
    plt.legend()

    # Plot de la perte
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.title("Courbe de Perte")
    plt.xlabel("Époques")
    plt.ylabel("Perte")
    plt.legend()

    plt.savefig("training_history.png")
    plt.show()

if __name__ == "__main__":
    # 1. Charger les données
    print("Chargement des données...")
    X, y = load_data()
    if X is None:
        exit()
    
    print(f"Données chargées : {len(X)} images.")
    
    # 2. Diviser en jeux d'entraînement et de validation
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 3. Construire le modèle
    model = build_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    
    # 4. Compiler le modèle
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    # Sauvegarde le meilleur modèle
    model_checkpoint = ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True, monitor='val_loss')
    
    # 6. Entraîner le modèle
    print("\nDébut de l'entraînement...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping, model_checkpoint]
    )
    
    print(f"\nEntraînement terminé. Le meilleur modèle a été sauvegardé dans '{MODEL_SAVE_PATH}'.")
    
    # 7. Afficher les résultats
    plot_history(history)













