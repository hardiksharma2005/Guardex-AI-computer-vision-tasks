"""Slit-scan ground truth: stack, per frame, the strip of belt that crosses the count line.
Each object that crosses the line appears exactly once in the panorama -> count it by eye.
Independent of the detector/tracker (uses only the measured belt displacement per frame)."""
import cv2, numpy as np, sys
video, line_x, y0, y1, px_per_frame, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
cap = cv2.VideoCapture(video); strips = []; acc = 0.0
while True:
    ok, fr = cap.read()
    if not ok: break
    fr = cv2.resize(fr, (640, 360))
    acc += px_per_frame; d = int(round(acc)); acc -= d
    if d > 0: strips.append(fr[y0:y1, line_x:line_x + d][:, ::-1])   # objects move right->left
pano = np.hstack(strips)
for x in range(0, pano.shape[1], 100):
    cv2.line(pano, (x, 0), (x, 8), (0, 0, 255), 2); cv2.putText(pano, str(x), (x + 2, 20), 0, 0.4, (0, 0, 255), 1)
chunk = 1400
for i in range(0, pano.shape[1], chunk):
    cv2.imwrite(f"{out}_{i // chunk}.jpg", pano[:, i:i + chunk])
print(out, pano.shape)
