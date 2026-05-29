"""
Interactive annotation tool (polygon) for mask creation.

Usage:
  python tools/annotation_tool.py --images <images_folder>

Controls:
  - Draw polygon by clicking points.
  - Press Enter to finalize polygon and enable saving.
  - Press 's' to save current polygon as mask (saved in data/annotations/)
  - Press 'n' to skip to next image (without saving)
  - Press 'q' to quit

Saves mask files with same base filename + _mask.png
"""

import argparse
import os
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import PolygonSelector


class Annotator:
    def __init__(self, image_paths, out_dir):
        self.image_paths = image_paths
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.index = 0
        self.verts = None
        self.figure, self.ax = plt.subplots()
        self.poly_selector = None
        plt.connect('key_press_event', self.on_key)

    def load_image(self, path):
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"Unable to read image: {path}")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img_rgb

    def save_mask(self, image_path, verts):
        img = cv2.imread(str(image_path))
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if verts is None or len(verts) < 3:
            print("No polygon to save")
            return
        pts = np.array(verts, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        out_path = self.out_dir / (Path(image_path).stem + '_mask.png')
        cv2.imwrite(str(out_path), mask)
        print(f"Saved mask: {out_path}")

    def onselect(self, verts):
        self.verts = verts
        # Draw the polygon overlay
        self.ax.lines = []
        xs = [p[0] for p in verts] + [verts[0][0]]
        ys = [p[1] for p in verts] + [verts[0][1]]
        self.ax.plot(xs, ys, '-r')
        self.figure.canvas.draw_idle()

    def on_key(self, event):
        key = event.key
        if key == 'enter':
            # finalize polygon
            print('Polygon finalized — press s to save, n to next, q to quit')
        elif key == 's':
            if self.verts is None:
                print('No polygon to save')
            else:
                self.save_mask(self.image_paths[self.index], self.verts)
        elif key == 'n':
            self.next_image()
        elif key == 'q':
            plt.close(self.figure)

    def show_image(self):
        self.ax.clear()
        path = self.image_paths[self.index]
        img = self.load_image(path)
        self.ax.imshow(img)
        self.ax.set_title(f"{Path(path).name} — idx {self.index+1}/{len(self.image_paths)}")
        self.verts = None
        if self.poly_selector is not None:
            self.poly_selector.disconnect_events()
        self.poly_selector = PolygonSelector(self.ax, self.onselect, useblit=True, lineprops=dict(color='yellow', linewidth=2))
        plt.draw()

    def next_image(self):
        self.index += 1
        if self.index >= len(self.image_paths):
            print('No more images — exiting')
            plt.close(self.figure)
            return
        self.show_image()

    def run(self):
        if not self.image_paths:
            print('No images provided')
            return
        self.show_image()
        plt.show()


def collect_images(folder):
    p = Path(folder)
    if not p.exists():
        raise RuntimeError(f'Folder not found: {folder}')
    exts = {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}
    images = [str(f) for f in sorted(p.iterdir()) if f.suffix.lower() in exts]
    return images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', required=True, help='Folder with images to annotate')
    parser.add_argument('--out', default='data/annotations/masks', help='Output folder for masks')
    args = parser.parse_args()

    images = collect_images(args.images)
    print(f'Found {len(images)} images')
    annot = Annotator(images, args.out)
    annot.run()


if __name__ == '__main__':
    main()
