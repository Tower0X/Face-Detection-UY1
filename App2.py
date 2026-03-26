import streamlit as st
import torch
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from ultralytics import YOLO
from PIL import Image, ImageDraw
import numpy as np
import os
import time

# --- CONFIGURATION DES CHEMINS (UNIVERSEL) ---
# Cette ligne permet de trouver le dossier du projet peu importe l'ordinateur
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(page_title="Face Detect Pro - UY1", page_icon="👤", layout="wide")

# Style CSS pour l'esthétique
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { 
        background-color: #ffffff; 
        padding: 15px; 
        border-radius: 10px; 
        border-left: 5px solid #007bff;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .footer { text-align: center; color: gray; font-size: 0.8em; margin-top: 50px; }
    </style>
    """, unsafe_allow_html=True)

# --- BARRE LATÉRALE ---
with st.sidebar:
    st.title("⚙️ Réglages App")
    st.markdown("---")
    model_option = st.radio("Choisir l'Architecture :", ('YOLOv8', 'Faster R-CNN'))
    conf_threshold = st.slider("Seuil de Confiance", 0.1, 1.0, 0.45, 0.05)
    st.markdown("---")
    st.info("**Note technique :** YOLOv8 (Single-Stage) privilégie la vitesse. Faster R-CNN (Two-Stage) est historiquement reconnu pour sa précision sur les petits objets.")

# --- EN-TÊTE ---
st.title("👤 Système de Localisation de Visages")
st.write("Analyse comparative de modèles de Deep Learning sur Dataset de Conférence (UY1)")

# --- SYSTÈME D'ONGLETS ---
tab1, tab2 = st.tabs(["🔍 Démonstration Live", "📊 Métriques d'Entraînement"])

# --- ONGLET 1 : DÉMONSTRATION ---
with tab1:
    uploaded_file = st.file_uploader("Étape 1 : Chargez une image de test...", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        col_img, col_res = st.columns(2)

        with col_img:
            st.markdown("### 🖼️ Image Originale")
            st.image(image, use_container_width=True)

        with col_res:
            # --- FONCTIONS D'INFÉRENCE ---
            
            @st.cache_resource
            def load_yolo_model():
                path = os.path.join(BASE_DIR, "runs", "detect", "yolov8_faces", "weights", "best.pt")
                return YOLO(path)

            @st.cache_resource
            def load_rcnn_model():
                path = os.path.join(BASE_DIR, "faster_rcnn_faces.pth")
                model = fasterrcnn_resnet50_fpn(weights=None)
                in_features = model.roi_heads.box_predictor.cls_score.in_features
                model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
                if os.path.exists(path):
                    model.load_state_dict(torch.load(path, map_location=torch.device('cpu')))
                model.eval()
                return model

            # --- EXÉCUTION ---
            start_time = time.time()
            
            if model_option == 'YOLOv8':
                model = load_yolo_model()
                results = model.predict(image, conf=conf_threshold)
                res_img = results[0].plot()
                face_count = len(results[0].boxes)
            else:
                model = load_rcnn_model()
                transform = T.ToTensor()
                img_tensor = transform(image).unsqueeze(0)
                with torch.no_grad():
                    pred = model(img_tensor)[0]
                
                # Dessin sur l'image
                temp_img = image.copy()
                draw = ImageDraw.Draw(temp_img)
                face_count = 0
                for box, score in zip(pred['boxes'], pred['scores']):
                    if score > conf_threshold:
                        b = box.numpy()
                        draw.rectangle([(b[0], b[1]), (b[2], b[3])], outline="red", width=4)
                        face_count += 1
                res_img = np.array(temp_img)

            inference_time = time.time() - start_time

            # --- AFFICHAGE DES RÉSULTATS ---
            st.markdown(f"### 🎯 Résultat {model_option}")
            st.image(res_img, use_container_width=True)
            
            st.markdown("#### 📊 Analyse de l'inférence")
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric(label="Visages détectés", value=face_count)
            with m2:
                st.metric(label="Latence (secondes)", value=f"{inference_time:.3f}s")
            with m3:
                # Rappel des scores mAP calculés
                score_val = "0.472" if model_option == 'YOLOv8' else "0.812"
                st.metric(label="Score mAP50", value=score_val)

# --- ONGLET 2 : MÉTRIQUES ---
with tab2:
    st.header("Analyse des Performances Globales")
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🚀 YOLOv8n")
        st.write("- **mAP50 :** 0.4719")
        st.write("- **Précision :** 83.4%")
        st.write("- **Rappel :** 87.9%")
    
    with c2:
        st.subheader("🕰️ Faster R-CNN")
        st.write("- **Architecture :** ResNet-50-FPN")
        st.write("- **Status :** Modèle lourd, haute densité")
        st.write("- **Temps moyen :** ~0.5s")

    st.divider()
    
    st.subheader("Courbes d'Entraînement YOLO")
    yolo_results_img = os.path.join(BASE_DIR, "runs", "detect", "yolov8_faces", "results.png")
    if os.path.exists(yolo_results_img):
        st.image(yolo_results_img, caption="Evolution de la Loss et du mAP sur 41 époques")
    else:
        st.info("Le fichier de graphiques results.png sera affiché ici après synchronisation Git.")

st.markdown("<div class='footer'>Tower Tangomo | Master Data Science | UY1 | 2026</div>", unsafe_allow_html=True)