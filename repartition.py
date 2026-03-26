import os
import random
import shutil

# --- CONFIGURATION DES CHEMINS ---
# On utilise les noms exacts vus sur ta capture d'écran
base_dir = os.path.dirname(os.path.abspath(__file__))
source_img = os.path.join(base_dir, "Source_Data", "images") 
source_lab = os.path.join(base_dir, "Source_Data", "labels")

# Dossiers de destination (Majuscules respectées)
folders = ["Train", "Validation", "Test"]

# --- VÉRIFICATION ---
if not os.path.exists(source_img):
    print(f"ERREUR : Le dossier des images est introuvable ici : {source_img}")
    print("Vérifie que ton dossier dans Source_Data s'appelle bien 'images' et non 'images origines'")
    exit()

# Liste des images avec plusieurs extensions possibles
extensions = ('.jpg', '.JPG', '.jpeg', '.JPEG', '.png', '.PNG')
images = [f for f in os.listdir(source_img) if f.endswith(extensions)]

print(f"Nombre d'images trouvées : {len(images)}")

if len(images) == 0:
    print("Aucune image trouvée. Vérifie le nom du dossier ou l'extension des fichiers.")
    exit()

# Mélange aléatoire
random.shuffle(images)

# --- CALCUL DES PARTS (70% / 15% / 15%) ---
n = len(images)
train_split = int(n * 0.7)
val_split = train_split + int(n * 0.15)

# --- FONCTION DE COPIE ---
def dispatch(file_list, target_folder):
    img_dest = os.path.join(base_dir, target_folder, "images")
    lab_dest = os.path.join(base_dir, target_folder, "labels")
    
    # Création des sous-dossiers s'ils n'existent pas
    os.makedirs(img_dest, exist_ok=True)
    os.makedirs(lab_dest, exist_ok=True)
    
    count = 0
    for f in file_list:
        # Copie de l'image
        shutil.copy(os.path.join(source_img, f), os.path.join(img_dest, f))
        
        # Copie du label (même nom mais .txt)
        label_name = os.path.splitext(f)[0] + ".txt"
        label_src_path = os.path.join(source_lab, label_name)
        
        if os.path.exists(label_src_path):
            shutil.copy(label_src_path, os.path.join(lab_dest, label_name))
            count += 1
    
    print(f"Dossier {target_folder} : {len(file_list)} images et {count} labels copiés.")

# --- EXÉCUTION ---
dispatch(images[:train_split], "Train")
dispatch(images[train_split:val_split], "Validation")
dispatch(images[val_split:], "Test")

print("\nRépartition terminée !")