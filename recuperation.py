from ultralytics import YOLO

# Charge le modèle entraîné (le fichier "best.pt" créé à l'époque 50)
model = YOLO(r'C:\Users\REGI GROUP\Desktop\Dataset_Tp\runs\detect\yolov8_faces\weights\best.pt')

# Exporte au format ONNX
success = model.export(format='onnx')
print(f"Export terminé avec succès : {success}")