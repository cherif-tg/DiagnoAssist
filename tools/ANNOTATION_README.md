Annotation tool (interactive polygon)

Usage:

1. Activate your virtualenv and ensure dependencies are installed (OpenCV, matplotlib, numpy).

2. Run the tool pointing to the images folder, for example:

```bash
python tools/annotation_tool.py --images "src/data/archive (2)/cell_images/cell_images/Parasitized" --out data/annotations/masks
```

3. Controls while annotating:
- Click to draw polygon vertices.
- Press Enter to finalize polygon.
- Press `s` to save the current polygon as a mask (saved as `<image>_mask.png` in the output folder).
- Press `n` to skip to next image without saving.
- Press `q` to quit the annotation session.

Notes:
- Masks are binary PNGs (0 background, 255 inside polygon) with same image resolution.
- The tool uses matplotlib's interactive window; run on a local machine with GUI support.
