import os
import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

# --- 1. Configuration exacte des chemins ---
BASE_DIR = r"C:\Users\REGI GROUP\Desktop\Dataset_Tp"
# Correspondance exacte avec vos majuscules
TRAIN_IMG = os.path.join(BASE_DIR, "Train", "images")
TRAIN_LAB = os.path.join(BASE_DIR, "Train", "labels")

class FaceDataset(Dataset):
    def __init__(self, img_dir, lab_dir):
        self.img_dir = img_dir
        self.lab_dir = lab_dir
        # Récupère tous les fichiers images, peu importe les majuscules (.JPG, .jpg, .png)
        self.imgs = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    def __getitem__(self, idx):
        img_filename = self.imgs[idx]
        img_path = os.path.join(self.img_dir, img_filename)
        
        # Le fichier texte porte le même nom que l'image
        label_filename = os.path.splitext(img_filename)[0] + ".txt"
        label_path = os.path.join(self.lab_dir, label_filename)
        
        img = Image.open(img_path).convert("RGB")
        width, height = img.size
        
        boxes = []
        labels = []
        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        c, x, y, w, h = map(float, parts[:5])
                        
                        # Conversion mathématique du format YOLO vers Faster R-CNN
                        xmin = (x - w / 2) * width
                        ymin = (y - h / 2) * height
                        xmax = (x + w / 2) * width
                        ymax = (y + h / 2) * height
                        
                        # Sécurité : Empêcher les coordonnées de sortir de l'image
                        xmin = max(0, xmin)
                        ymin = max(0, ymin)
                        xmax = min(width, xmax)
                        ymax = min(height, ymax)
                        
                        # Ne garder que les boîtes valides
                        if xmax > xmin and ymax > ymin:
                            boxes.append([xmin, ymin, xmax, ymax])
                            labels.append(1) # Classe 1 = Visage

        # Sécurité : Si l'image n'a pas de visages (background)
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        
        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        
        img = T.ToTensor()(img)
        return img, target

    def __len__(self):
        return len(self.imgs)

# --- 2. Préparation du modèle ---
def get_model(num_classes):
    # weights='DEFAULT' est la norme moderne pour charger les meilleurs poids pré-entraînés
    model = fasterrcnn_resnet50_fpn(weights='DEFAULT')
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

# --- 3. Lancement de l'entraînement ---
if __name__ == "__main__":
    print(f"--- Vérification des dossiers ---")
    if not os.path.exists(TRAIN_IMG):
        raise FileNotFoundError(f"Erreur : Le dossier {TRAIN_IMG} est introuvable.")
        
    dataset = FaceDataset(TRAIN_IMG, TRAIN_LAB)
    print(f"Succès ! Nombre d'images trouvées pour l'entraînement : {len(dataset)}")
    
    if len(dataset) == 0:
        raise ValueError("Aucune image trouvée. Arrêt du script.")

    device = torch.device('cpu')
    
    # Fonction pour assembler correctement les lots (batches) de cibles de tailles différentes
    def collate_fn(batch):
        return tuple(zip(*batch))

    data_loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)

    model = get_model(num_classes=2) # 2 classes: Background (0) + Visage (1)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)

    print("\n--- Début de l'entraînement Faster R-CNN sur CPU ---")
    model.train()

    for epoch in range(15):
        epoch_loss = 0
        for batch_idx, (images, targets) in enumerate(data_loader):
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            epoch_loss += losses.item()
            
            # Affiche la progression tous les 10 lots pour rassurer sur le fait que ça tourne
            if batch_idx % 10 == 0:
                print(f"  Époque {epoch+1}/15 | Lot {batch_idx}/{len(data_loader)} | Loss actuelle: {losses.item():.4f}")
                
        print(f"==> FIN ÉPOQUE {epoch+1}/15 - Loss moyenne totale : {epoch_loss/len(data_loader):.4f}\n")

    torch.save(model.state_dict(), "faster_rcnn_faces.pth")
    print("Entraînement terminé avec succès ! Le modèle est sauvegardé sous 'faster_rcnn_faces.pth'")