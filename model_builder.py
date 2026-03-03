from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization

def build_model(input_shape=(48, 48, 3)):
    """
    Construit et retourne un modèle CNN pour la classification binaire.
    """
    model = Sequential([
        Conv2D(16, (3, 3), activation='relu', input_shape=input_shape, padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # Conv2D(128, (3, 3), activation='relu', padding='same'),
        # BatchNormalization(),
        # MaxPooling2D((2, 2)),
        
        # Aplatir les features maps en un vecteur
        Flatten(),
        
        # Couche dense (entièrement connectée)
        Dense(32, activation='relu'),
        Dropout(0.6), # Prévient le sur-apprentissage
        
        # Couche de sortie
        Dense(1, activation='sigmoid')
    ])
    
    return model