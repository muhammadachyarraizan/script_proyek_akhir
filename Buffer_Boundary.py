
import numpy as np
from matplotlib.path import Path as MplPath
from shapely.geometry import Polygon

BUFFER_DIST = 0.75
BOUNDARY = find_one("boundary_surface_stockpile_XYZ_noheader.csv")

# ------------------------------------------------------------------
# Boundary + 0.75 m outward support buffer
# ------------------------------------------------------------------
b = np.loadtxt(BOUNDARY, delimiter=",", dtype=np.float64)
if np.allclose(b[0, :2], b[-1, :2]):
    b = b[:-1]

poly = Polygon(b[:, :2])
if not poly.is_valid:
    poly = poly.buffer(0)
buffer_poly = poly.buffer(BUFFER_DIST, join_style=2)

buffer_xy = np.asarray(buffer_poly.exterior.coords, dtype=np.float64)
buffer_path = MplPath(buffer_xy, closed=True)

print("\nBOUNDARY")
print("Original area:", float(poly.area), "m2")
print("Buffered area:", float(buffer_poly.area), "m2")
print("Buffer distance:", BUFFER_DIST, "m")

