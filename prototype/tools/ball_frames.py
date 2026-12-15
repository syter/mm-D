import cv2, numpy as np, sys, glob
d = sys.argv[1]
a, b = int(sys.argv[2]), int(sys.argv[3])
for i in range(a, b + 1):
    img = cv2.imread(f"{d}/f_{i:03d}.png")
    prev = cv2.imread(f"{d}/f_{i-1:03d}.png")
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # pickleball yellow / yellow-green
    m = cv2.inRange(hsv, (20, 50, 110), (45, 255, 255))
    diff = cv2.absdiff(img, prev).max(axis=2)
    m = cv2.bitwise_and(m, (diff > 15).astype(np.uint8) * 255)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    c = [(int(st[k, 4]), round(cen[k, 0]), round(cen[k, 1]), int(st[k, 2]), int(st[k, 3]))
         for k in range(1, n) if 2 <= st[k, 4] <= 400]
    c.sort(reverse=True)
    print(i, c[:5])
