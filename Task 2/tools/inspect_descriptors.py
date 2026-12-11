"""Print every candidate's distance to each exemplar: the table the match thresholds were set from."""
import cv2, sys
sys.path.insert(0, ".")
from src.config import load_config
from src.exemplar import build_exemplar, load_exemplar_boxes
from src.preprocess import object_scale, prepare
from src.proposals import propose
from src.descriptors import lbp_image, describe, describe_exemplar, bhattacharyya
img = sys.argv[1] if len(sys.argv) > 1 else "data/images/main.jpg"
cfg = load_config()
bgr, hsv, s = prepare(cv2.imread(img), cfg, object_scale(load_exemplar_boxes("data/exemplars/main.json", 1.0).values(), cfg))
exs = [build_exemplar(n, hsv, b, cfg) for n, b in load_exemplar_boxes("data/exemplars/main.json", s).items()]
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
lbp = lbp_image(gray)
ed = [describe_exemplar(hsv, lbp, e, cfg) for e in exs]
print("exemplar-vs-exemplar  colour", round(bhattacharyya(ed[0]["color"], ed[1]["color"]), 3),
      " texture", round(bhattacharyya(ed[0]["texture"], ed[1]["texture"]), 3))
regions, _ = propose(bgr, hsv, exs, cfg)
print(f"{'search':7}{'box':22}{'cA':>6}{'cO':>6}{'tA':>6}{'tO':>6}{'area':>6}{'circ':>6}{'sol':>6}")
for r in sorted(regions, key=lambda r: r["box"][0]):
    d = describe(hsv, lbp, r["mask"], cfg, exs[r["cls"]].area)
    cA, cO = (bhattacharyya(d["color"], e["color"]) for e in ed)
    tA, tO = (bhattacharyya(d["texture"], e["texture"]) for e in ed)
    sh = d["shape"]
    print(f"{exs[r['cls']].name:7}{str(r['box']):22}{cA:6.2f}{cO:6.2f}{tA:6.2f}{tO:6.2f}{sh['area_ratio']:6.2f}{sh['circularity']:6.2f}{sh['solidity']:6.2f}")
