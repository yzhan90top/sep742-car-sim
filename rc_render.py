"""Oblique chase camera and procedural RC chassis for the SEP742 demo."""
import math

import cv2
import numpy as np


def chase_view(floor, ground_pixels, x, y, heading, steer, distance):
    width, height, focal = 452, 460, 410
    eye = np.array([x + 0.43, y - 0.73, 0.62])
    forward = np.array([x, y + 0.43, 0.0]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    row, col = np.indices((height, width), dtype=np.float32)
    ray = forward + (col[..., None] - width * .5) / focal * right - (row[..., None] - height * .52) / focal * up
    t = -eye[2] / np.minimum(ray[..., 2], -0.001)
    gx, gy = ground_pixels(eye[0] + t * ray[..., 0], eye[1] + t * ray[..., 1])
    panel = cv2.remap(floor, gx.astype('float32'), gy.astype('float32'), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=(62, 57, 53))

    def project(vertices):
        relative = np.asarray(vertices) - eye
        depth = relative @ forward
        uv = np.column_stack((width * .5 + focal * (relative @ right) / depth,
                              height * .52 - focal * (relative @ up) / depth))
        return np.rint(uv).astype(np.int32), depth.mean()

    cos, sin = math.cos(heading), math.sin(heading)

    def world(p):
        u, v, z = p
        return [x + cos * u + sin * v, y - sin * u + cos * v, z]

    shadow = [world((.110 * math.cos(a), .1 + .20 * math.sin(a), 0))
              for a in np.linspace(0, 2 * math.pi, 32, endpoint=False)]
    mask = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(mask, project(shadow)[0], 150, cv2.LINE_AA)
    panel = (panel * (1.0 - cv2.GaussianBlur(mask, (21, 21), 0)[..., None] / 255)).astype('uint8')
    faces = []

    def face(vertices, color):
        points, depth = project([world(p) for p in vertices])
        faces.append((depth, points, color))

    def box(u, v, z, w, length, h, color, inset=0):
        lower = [(u-w/2, v-length/2, z), (u+w/2, v-length/2, z),
                 (u+w/2, v+length/2, z), (u-w/2, v+length/2, z)]
        upper = [(a + math.copysign(inset, u-a), b + math.copysign(inset, v-b), z+h)
                 for a, b, _ in lower]
        for i, light in enumerate((.62, .81, .89, .71)):
            j = (i+1) % 4
            face([lower[i], lower[j], upper[j], upper[i]], tuple(int(c*light) for c in color))
        face(upper, color)

    box(0, .105, .031, .123, .318, .032, (45, 53, 55), .004)
    box(0, .085, .063, .119, .275, .035, (186, 122, 38), .008)
    box(0, .080, .098, .098, .119, .037, (71, 63, 49), .015)
    box(0, .214, .064, .098, .043, .018, (156, 99, 30), .006)
    box(0, .229, .083, .043, .029, .083, (39, 40, 42))
    box(0, .239, .151, .048, .041, .025, (90, 86, 75), .002)
    box(0, -.042, .052, .113, .021, .012, (30, 34, 36))
    for u in (-.040, .040):
        box(u, -.052, .064, .023, .007, .012, (43, 57, 212))
        box(u, .246, .071, .023, .010, .009, (197, 224, 245))

    for u in (-.070, .070):
        for v in (0, .21):
            a = steer if v else 0
            c, s = math.cos(a), math.sin(a)

            def tire(side, radius, phase):
                along = radius * math.cos(phase)
                return (u + side*c + along*s, v - side*s + along*c,
                        .035 + radius * math.sin(phase))

            count = 18
            phases = 2 * math.pi * np.arange(count + 1) / count + distance / .035
            for i in range(count):
                p, q = phases[i:i+2]
                g = 33 + (i % 2) * 9 + int(8 * math.sin(p))
                face([tire(-.013, .035, p), tire(.013, .035, p),
                      tire(.013, .035, q), tire(-.013, .035, q)], (g,g,g))
            for side in (-.013, .013):
                face([tire(side, .035, p) for p in phases[:-1]], (38, 39, 40))
                face([tire(side*1.04, .019, p) for p in phases[:-1]], (124, 127, 127))
                face([tire(side*1.08, .008, p) for p in phases[:-1]], (59, 61, 62))
    for _, points, color in sorted(faces, key=lambda item: -item[0]):
        cv2.fillConvexPoly(panel, points, color, cv2.LINE_AA)
    return panel
