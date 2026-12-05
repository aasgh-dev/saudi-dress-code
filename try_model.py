"""Try the model on an image, a folder of images, or the webcam.

    python try_model.py --source photo.jpg
    python try_model.py --source my_photos_folder
    python try_model.py --source camera        (press q to quit)

How it works:
    1. YOLOv8n finds every person in the image.
    2. Each person is cropped and passed to an EfficientNet-B0 classifier,
       which gives three probabilities: thobe, ghutra, igal.
    3. If every REQUIRED item (thobe, ghutra) is above --threshold the person
       is COMPLIANT, otherwise the missing items are shown. The igal is not
       required because it is small and hard to detect; it is reported only.

Annotated images go to the --out folder. Camera frames are never saved.
"""
import argparse
import os

import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))  # project folder, so default paths work from anywhere
NAMES = ["thobe", "ghutra", "igal"]                 # order of the classifier's three outputs
REQUIRED = {"thobe", "ghutra"}                      # igal is optional: small and hard to detect

# ---------------------------------------------------------------------------
# Command-line options
# ---------------------------------------------------------------------------
p = argparse.ArgumentParser()
p.add_argument("--source", required=True, help="image path, folder path, or camera")
p.add_argument("--weights", default=os.path.join(HERE, "models", "merged_best.pt"),
               help="trained attire classifier (EfficientNet-B0)")
p.add_argument("--yolo", default=os.path.join(HERE, "yolov8n.pt"), help="person detector")
p.add_argument("--out", default=os.path.join(HERE, "results", "try"), help="where annotated images are saved")
p.add_argument("--threshold", type=float, default=0.5,
               help="an item counts as present when its probability is at least this value")
p.add_argument("--conf", type=float, default=0.35,
               help="minimum YOLO confidence for a person; lower it if people are missed")
p.add_argument("--camera-id", type=int, default=0, help="webcam number; try 1 if 0 does not open")
a = p.parse_args()

# ---------------------------------------------------------------------------
# Load the models
# ---------------------------------------------------------------------------
dev = "cuda" if torch.cuda.is_available() else "cpu"  # use the GPU when available

# Build the same network used in training: EfficientNet-B0 with its last layer
# replaced by 3 outputs, then load the trained weights.
clf = models.efficientnet_b0(weights=None)
clf.classifier[1] = nn.Linear(clf.classifier[1].in_features, 3)
clf.load_state_dict(torch.load(a.weights, map_location=dev))
clf = clf.to(dev).eval()  # eval mode: turns off dropout and batch-norm updates

det = YOLO(a.yolo)  # pretrained YOLOv8n (COCO); only the "person" class is used

# Same preprocessing as validation during training: resize to 224x224
# and normalise with the ImageNet mean and standard deviation.
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def analyse(frame):
    """Draw results on a BGR frame and return one result per detected person."""
    H, W = frame.shape[:2]
    out = []
    # Detect people only (COCO class 0).
    for b in det.predict(frame, classes=[0], conf=a.conf, imgsz=640, device=dev, verbose=False)[0].boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        bw, bh = x2 - x1, y2 - y1

        # Widen the box: 10% left/right, 15% on top so the ghutra is not cut off,
        # 3% at the bottom. These are the same margins used to crop the training
        # images, so the classifier sees what it was trained on.
        cx1, cy1 = max(0, int(x1 - .10 * bw)), max(0, int(y1 - .15 * bh))
        cx2, cy2 = min(W, int(x2 + .10 * bw)), min(H, int(y2 + .03 * bh))
        crop = cv2.cvtColor(frame[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)  # OpenCV is BGR, the model expects RGB

        # Classify the crop. Sigmoid (not softmax) because the three items are
        # independent: each probability is between 0 and 1 on its own.
        with torch.no_grad():
            probs = torch.sigmoid(clf(tf(Image.fromarray(crop)).unsqueeze(0).to(dev)))[0].tolist()

        # Decision rule: a REQUIRED item below the threshold is reported as missing.
        # The igal probability is still computed and printed, but never fails the check.
        missing = [n for n, v in zip(NAMES, probs) if n in REQUIRED and v < a.threshold]
        color = (0, 170, 0) if not missing else (0, 0, 220)  # green = compliant, red = not (BGR)
        text = "COMPLIANT" if not missing else "MISSING: " + ",".join(missing)

        # Draw the box and label on the frame.
        cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), color, 2)
        cv2.putText(frame, text, (cx1, max(18, cy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        out.append((text, probs))
    return out


if a.source == "camera":
    # Live webcam: analyse every frame and show it. Nothing is saved to disk.
    cap = cv2.VideoCapture(a.camera_id)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Try --camera-id 1")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        analyse(frame)
        cv2.imshow("Uniform check - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
else:
    # One image, or every image in a folder.
    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    paths = ([os.path.join(a.source, f) for f in sorted(os.listdir(a.source)) if f.lower().endswith(exts)]
             if os.path.isdir(a.source) else [a.source])
    os.makedirs(a.out, exist_ok=True)
    for path in paths:
        frame = cv2.imread(path)
        if frame is None:
            print(f"{path}: could not read image")
            continue
        results = analyse(frame)

        # Print the decision and the three probabilities for each person.
        print(f"\n{os.path.basename(path)}: {len(results)} person(s)")
        if not results:
            print("  no person detected")
        for i, (text, pr) in enumerate(results, 1):
            print(f"  person {i}: {text} | thobe={pr[0]:.2f} ghutra={pr[1]:.2f} igal={pr[2]:.2f}")

        # Save the annotated image with the same file name.
        cv2.imwrite(os.path.join(a.out, os.path.basename(path)), frame)
    print(f"\nAnnotated images saved to: {a.out}")
