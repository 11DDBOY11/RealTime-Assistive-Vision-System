from ultralytics import YOLO

# 1. Load the standard, pre-trained YOLO26-Nano model weights
model = YOLO("yolo26n.pt") #

# 2. Modify and export it to OpenVINO framework[cite: 1]
model.export(format="openvino", half=True, end2end=True) #[cite: 1]

print("Optimization Complete! Check the 'yolo26n_openvino_model/' directory.") #[cite: 1]