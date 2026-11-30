"""Desktop GUI: load an image, drag boxes to segment objects, save the label mask."""

import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from PyQt5.QtGui import QBrush, QColor, QImage, QKeySequence, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QPushButton,
    QShortcut,
    QVBoxLayout,
    QWidget,
)
from skimage import io

from ..data.preprocessing import to_rgb
from ..inference import UniSegPredictor
from ..utils.visualization import PALETTE

OVERLAY_ALPHA = 0.2
HANDLE_RADIUS = 5


def to_pixmap(rgb: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(rgb.astype(np.uint8))
    height, width, _ = rgb.shape
    return QPixmap.fromImage(QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888))


class SegmentationWindow(QWidget):
    def __init__(self, predictor: UniSegPredictor):
        super().__init__()
        self.setWindowTitle("UniSeg")
        self.predictor = predictor

        self.image: Optional[np.ndarray] = None
        self.image_path: Optional[Path] = None
        self.labels: Optional[np.ndarray] = None  # RGB overlay of all segmented objects
        self.undo_stack: list = []
        self.scene: Optional[QGraphicsScene] = None
        self.background = None
        self.drag_start = None
        self.drag_items: list = []

        self.view = QGraphicsView()
        self.view.setRenderHint(QPainter.Antialiasing)

        load_button = QPushButton("Load Image")
        save_button = QPushButton("Save Mask")
        load_button.clicked.connect(self.load_image)
        save_button.clicked.connect(self.save_mask)

        buttons = QHBoxLayout()
        buttons.addWidget(load_button)
        buttons.addWidget(save_button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.view)
        layout.addLayout(buttons)

        QShortcut(QKeySequence("Ctrl+Q"), self).activated.connect(self.close)
        QShortcut(QKeySequence("Ctrl+Z"), self).activated.connect(self.undo)

        self.load_image()

    # ------------------------------------------------------------------ image I/O
    def load_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose image to segment", ".", "Images (*.png *.jpg *.jpeg *.bmp *.tif)"
        )
        if not path:
            return
        self.image = to_rgb(io.imread(path)).astype(np.uint8)
        self.image_path = Path(path)
        self.labels = np.zeros_like(self.image)
        self.undo_stack.clear()

        print("Computing image embedding (the window may freeze briefly)...")
        tic = time.perf_counter()
        self.predictor.set_image(self.image)
        print(f"Done in {time.perf_counter() - tic:.1f}s")

        height, width, _ = self.image.shape
        self.scene = QGraphicsScene(0, 0, width, height)
        self.background = self.scene.addPixmap(to_pixmap(self.image))
        self.scene.mousePressEvent = self.on_press
        self.scene.mouseMoveEvent = self.on_move
        self.scene.mouseReleaseEvent = self.on_release
        self.view.setScene(self.scene)

    def save_mask(self) -> None:
        if self.image_path is None:
            return
        out = self.image_path.with_name(self.image_path.stem + "_mask.png")
        io.imsave(out, self.labels, check_contrast=False)
        print(f"Saved {out}")

    # ------------------------------------------------------------------ drawing
    def _redraw(self) -> None:
        blended = Image.blend(Image.fromarray(self.image), Image.fromarray(self.labels), OVERLAY_ALPHA)
        self.scene.removeItem(self.background)
        self.background = self.scene.addPixmap(to_pixmap(np.array(blended)))
        self.background.setZValue(-1)

    def _clear_drag_items(self) -> None:
        for item in self.drag_items:
            self.scene.removeItem(item)
        self.drag_items.clear()

    def _handle(self, x: float, y: float):
        red = QColor("red")
        r = HANDLE_RADIUS
        return self.scene.addEllipse(x - r, y - r, 2 * r, 2 * r, pen=QPen(red), brush=QBrush(red))

    def _box(self, x: float, y: float):
        sx, sy = self.drag_start
        return min(x, sx), min(y, sy), max(x, sx), max(y, sy)

    def on_press(self, event) -> None:
        pos = event.scenePos()
        self.drag_start = (pos.x(), pos.y())
        self._clear_drag_items()
        self.drag_items.append(self._handle(pos.x(), pos.y()))

    def on_move(self, event) -> None:
        if self.drag_start is None:
            return
        pos = event.scenePos()
        self._clear_drag_items()
        x0, y0, x1, y1 = self._box(pos.x(), pos.y())
        self.drag_items.append(self._handle(*self.drag_start))
        self.drag_items.append(self._handle(pos.x(), pos.y()))
        self.drag_items.append(self.scene.addRect(x0, y0, x1 - x0, y1 - y0, pen=QPen(QColor("red"))))

    def on_release(self, event) -> None:
        if self.drag_start is None:
            return
        pos = event.scenePos()
        box = self._box(pos.x(), pos.y())
        self.drag_start = None
        self._clear_drag_items()

        mask = self.predictor.predict(box)
        self.undo_stack.append(self.labels.copy())
        self.labels[mask != 0] = PALETTE[(len(self.undo_stack) - 1) % len(PALETTE)]
        self._redraw()

    def undo(self) -> None:
        if not self.undo_stack:
            print("Nothing to undo")
            return
        self.labels = self.undo_stack.pop()
        self._redraw()


def run(checkpoint: str, model_type: str = "vit_b", device: Optional[str] = None) -> int:
    print("Loading UniSeg model...")
    predictor = UniSegPredictor.from_checkpoint(checkpoint, model_type=model_type, device=device)
    app = QApplication(sys.argv)
    window = SegmentationWindow(predictor)
    window.show()
    return app.exec_()
