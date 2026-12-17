"""PySide6 + PyVista viewer for volumetric brain MRI (NIfTI).

Load a scan, then either open a BraTS-style tumor mask or run the pretrained
segmentation model on a patient folder. Each tumor region gets its own color,
a smoothed surface and (for core/enhancing) a white outline. A vertical slider
on the right cuts the brain from the top down to look inside. An optional
atlas adds floating brain-region labels and reports where the tumor sits.
"""
import os
import sys

# Must be set before pyvistaqt/qtpy are imported, so they use PySide6
# even if PyQt5/PyQt6 are also installed.
os.environ["QT_API"] = "pyside6"

import nibabel as nib
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMainWindow, QMessageBox, QPushButton, QSlider,
    QVBoxLayout, QWidget,
)

# BraTS labels: value -> (name, color, surface opacity, outline?)
REGIONS = {
    1: ("Necrotic core", "red", 0.9, True),
    2: ("Edema", "limegreen", 0.25, False),
    4: ("Enhancing tumor", "yellow", 0.9, True),
}


def load_array(path):
    img = nib.load(path)
    data = np.asanyarray(img.dataobj).astype(np.float32)
    if data.ndim == 4:  # some files carry a trailing channel axis
        data = data[..., 0]
    return data, img.header.get_zooms()[:3], img.affine


def make_grid(data, spacing, name):
    grid = pv.ImageData(dimensions=data.shape, spacing=spacing)
    grid.point_data[name] = data.flatten(order="F")
    return grid


class SegWorker(QThread):
    """Runs the segmentation model off the UI thread."""
    status = Signal(str)
    done = Signal(object)  # (label_volume, dice_scores_or_None)
    failed = Signal(str)

    def __init__(self, folder):
        super().__init__()
        self.folder = folder

    def run(self):
        try:
            import segment  # heavy imports (torch, monai) happen here, not at startup
            label = segment.segment_case(self.folder, self.status.emit)
            scores = None
            gt_path = segment.find_ground_truth(self.folder)
            if gt_path:
                gt, _, _ = load_array(gt_path)
                if gt.shape == label.shape:
                    scores = segment.dice_scores(label, gt)
            self.done.emit((label, scores))
        except ImportError as e:
            self.failed.emit(f"Missing package: {e}\nInstall with: pip install torch monai")
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Brain MRI 3D Viewer (educational demo)")
        self.resize(1200, 860)

        self.brain_grid = None
        self.brain_actor = None
        self.clim = None
        self.scan_affine = None
        self.mask_surfs = {}   # label -> smoothed full surface
        self.mask_actors = {}  # label -> list of actors currently shown
        self.mask_values = None
        self.worker = None
        self.atlas = None
        self.atlas_paths = None
        self.tumor_overlap = {}
        self.scan_text = "No scan loaded."
        self.region_text = ""
        self.dice_text = ""
        self.tumor_text = ""

        # --- left control panel ---
        self.btn_scan = QPushButton("Open MRI scan (.nii/.nii.gz)")
        self.btn_mask = QPushButton("Open tumor mask (.nii/.nii.gz)")
        self.btn_seg = QPushButton("Run segmentation (pick patient folder)")
        self.btn_atlas = QPushButton("Load brain atlas (label .nii)")
        for b in (self.btn_mask, self.btn_seg, self.btn_atlas):
            b.setEnabled(False)
        self.status = QLabel(self.scan_text)
        self.status.setWordWrap(True)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(1, 100)
        self.slider.setValue(30)
        self.slider.setEnabled(False)

        self.fast_mode = QCheckBox("Fast mode (smoother rotation)")
        self.fast_mode.setChecked(True)

        self.checks = {}
        for lab, (name, color, _, _) in REGIONS.items():
            cb = QCheckBox(name)
            cb.setStyleSheet(f"QCheckBox {{ color: {color}; font-weight: bold; }}")
            cb.setChecked(True)
            cb.setEnabled(False)
            cb.toggled.connect(lambda on, l=lab: self.set_region_visible(l, on))
            self.checks[lab] = cb

        # brain-region labels
        self.show_labels = QCheckBox("Show brain region labels")
        self.show_labels.setChecked(True)
        self.show_labels.setEnabled(False)
        self.region_list = QListWidget()
        self.region_list.setFixedHeight(150)
        self.btn_all = QPushButton("All")
        self.btn_none = QPushButton("None")
        self.btn_near = QPushButton("Near tumor")
        for b in (self.btn_all, self.btn_none, self.btn_near):
            b.setEnabled(False)
        quick = QHBoxLayout()
        quick.addWidget(self.btn_all)
        quick.addWidget(self.btn_none)
        quick.addWidget(self.btn_near)

        disclaimer = QLabel("Educational use only. Not a medical diagnosis tool.")
        disclaimer.setWordWrap(True)

        panel = QVBoxLayout()
        panel.addWidget(self.btn_scan)
        panel.addWidget(self.btn_mask)
        panel.addWidget(self.btn_seg)
        panel.addWidget(self.btn_atlas)
        panel.addWidget(self.status)
        panel.addSpacing(6)
        panel.addWidget(QLabel("Brain opacity"))
        panel.addWidget(self.slider)
        panel.addWidget(self.fast_mode)
        panel.addSpacing(6)
        panel.addWidget(QLabel("Tumor regions"))
        for cb in self.checks.values():
            panel.addWidget(cb)
        panel.addSpacing(6)
        panel.addWidget(self.show_labels)
        panel.addWidget(self.region_list)
        panel.addLayout(quick)
        panel.addStretch()
        panel.addWidget(disclaimer)
        panel_widget = QWidget()
        panel_widget.setLayout(panel)
        panel_widget.setFixedWidth(280)

        # --- 3D view ---
        self.plotter = QtInteractor(self)
        self.plotter.set_background("black")

        # --- vertical cut slider (right side) ---
        self.cut_slider = QSlider(Qt.Vertical)
        self.cut_slider.setRange(1, 100)
        self.cut_slider.setValue(100)
        self.cut_slider.setEnabled(False)
        self.cut_label = QLabel("Cut\n100%")
        self.cut_label.setAlignment(Qt.AlignCenter)
        cut_col = QVBoxLayout()
        cut_col.addWidget(QLabel("Top"), alignment=Qt.AlignHCenter)
        cut_col.addWidget(self.cut_slider, stretch=1, alignment=Qt.AlignHCenter)
        cut_col.addWidget(QLabel("Base"), alignment=Qt.AlignHCenter)
        cut_col.addWidget(self.cut_label)
        cut_widget = QWidget()
        cut_widget.setLayout(cut_col)
        cut_widget.setFixedWidth(60)

        layout = QHBoxLayout()
        layout.addWidget(panel_widget)
        layout.addWidget(self.plotter.interactor, stretch=1)
        layout.addWidget(cut_widget)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

        # debounce so dragging the slider stays smooth
        self.cut_timer = QTimer(self)
        self.cut_timer.setSingleShot(True)
        self.cut_timer.setInterval(30)
        self.cut_timer.timeout.connect(self.apply_cut)

        self.btn_scan.clicked.connect(self.load_scan)
        self.btn_mask.clicked.connect(self.load_mask)
        self.btn_seg.clicked.connect(self.run_segmentation)
        self.btn_atlas.clicked.connect(self.pick_atlas)
        self.slider.valueChanged.connect(lambda _: self.render_brain(reset=False))
        self.fast_mode.toggled.connect(lambda _: self.apply_cut())
        self.cut_slider.valueChanged.connect(self.on_cut_changed)
        self.show_labels.toggled.connect(lambda _: self.rebuild_region_labels())
        self.region_list.itemChanged.connect(lambda _: self.rebuild_region_labels())
        self.btn_all.clicked.connect(lambda: self.set_all_regions(True))
        self.btn_none.clicked.connect(lambda: self.set_all_regions(False))
        self.btn_near.clicked.connect(self.select_tumor_regions)

    def refresh_status(self, extra=""):
        parts = [self.scan_text]
        for text in (self.region_text, self.dice_text, self.tumor_text, extra):
            if text:
                parts.append(text)
        self.status.setText("\n".join(parts))

    # ---------- cutting ----------
    def on_cut_changed(self, value):
        total = self.cut_slider.maximum()
        self.cut_label.setText(f"Cut\n{round(100 * value / total)}%")
        self.cut_timer.start()

    def apply_cut(self):
        self.render_brain(reset=False)
        self.rebuild_mask_actors()
        self.rebuild_region_labels()

    def current_brain_grid(self):
        """Brain volume trimmed to the slices at or below the cut."""
        nx, ny, nz = self.brain_grid.dimensions
        k = min(self.cut_slider.value(), nz)
        rate = (2, 2, 2) if self.fast_mode.isChecked() else (1, 1, 1)
        if k >= nz and rate == (1, 1, 1):
            return self.brain_grid
        # keep every 2nd voxel in fast mode: ~8x fewer voxels to draw
        return self.brain_grid.extract_subset(
            (0, nx - 1, 0, ny - 1, 0, k - 1), rate=rate)

    # ---------- brain ----------
    def render_brain(self, reset=False):
        if self.brain_grid is None:
            return
        if self.brain_actor is not None:
            self.plotter.remove_actor(self.brain_actor)
        scale = self.slider.value() / 100.0
        opacity = [0.0, 0.05 * scale, 0.2 * scale, 0.5 * scale, 1.0 * scale]
        self.brain_actor = self.plotter.add_volume(
            self.current_brain_grid(), scalars="intensity", cmap="gray",
            opacity=opacity, clim=self.clim, show_scalar_bar=False,
            reset_camera=reset,
        )
        self.plotter.render()

    def clear_mask(self):
        for actors in self.mask_actors.values():
            for a in actors:
                self.plotter.remove_actor(a)
        self.mask_actors = {}
        self.mask_surfs = {}
        self.mask_values = None
        self.tumor_overlap = {}
        self.region_text = ""
        self.dice_text = ""
        self.tumor_text = ""
        self.btn_near.setEnabled(False)
        for cb in self.checks.values():
            cb.setEnabled(False)

    def load_scan(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open MRI scan", "", "NIfTI (*.nii *.nii.gz)")
        if not path:
            return
        try:
            data, spacing, affine = load_array(path)
        except Exception as e:
            QMessageBox.critical(self, "Could not load scan", str(e))
            return
        self.clear_mask()
        self.scan_affine = affine
        self.brain_grid = make_grid(data, spacing, "intensity")
        nonzero = data[data > 0]
        lo, hi = np.percentile(nonzero, [1, 99]) if nonzero.size else (0, 1)
        self.clim = [float(lo), float(hi)]

        nz = data.shape[2]
        self.cut_slider.blockSignals(True)
        self.cut_slider.setRange(1, nz)
        self.cut_slider.setValue(nz)
        self.cut_slider.blockSignals(False)
        self.cut_label.setText("Cut\n100%")

        self.slider.setEnabled(True)
        self.cut_slider.setEnabled(True)
        self.render_brain(reset=True)
        self.btn_mask.setEnabled(True)
        self.btn_seg.setEnabled(True)
        self.btn_atlas.setEnabled(True)
        self.scan_text = f"Scan loaded: {os.path.basename(path)}\nShape: {data.shape}"
        self.refresh_status()
        if self.atlas_paths:  # re-align the atlas that was loaded earlier
            self.apply_atlas(*self.atlas_paths, quiet=True)

    # ---------- tumor mask ----------
    def load_mask(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open tumor mask", "", "NIfTI (*.nii *.nii.gz)")
        if not path:
            return
        try:
            data, _, _ = load_array(path)
        except Exception as e:
            QMessageBox.critical(self, "Could not load mask", str(e))
            return
        self.show_mask(np.rint(data).astype(np.int32))

    def show_mask(self, values):
        """values: integer label volume in the same voxel grid as the loaded scan."""
        if self.brain_grid is None:
            return
        if tuple(values.shape) != tuple(self.brain_grid.dimensions):
            QMessageBox.critical(
                self, "Shape mismatch",
                f"Mask shape {values.shape} does not match scan shape "
                f"{tuple(self.brain_grid.dimensions)}. Load the matching scan first.")
            return

        self.clear_mask()
        grid = pv.ImageData(dimensions=self.brain_grid.dimensions,
                            spacing=self.brain_grid.spacing)
        found = []
        for lab, (name, _, _, _) in REGIONS.items():
            if not np.any(values == lab):
                continue
            grid.point_data["bin"] = (values == lab).astype(np.float32).flatten(order="F")
            # blur the binary mask first so the surface isn't stair-stepped
            soft = grid.gaussian_smooth(std_dev=1.5, scalars="bin")
            surf = soft.contour([0.5], scalars="bin")
            if surf.n_points == 0:
                continue
            surf = surf.smooth(n_iter=50)
            surf["z"] = surf.points[:, 2]
            self.mask_surfs[lab] = surf
            self.checks[lab].setEnabled(True)
            self.checks[lab].setChecked(True)
            found.append(name)

        if not found:
            QMessageBox.information(self, "Empty mask", "No tumor voxels found in this mask.")
            self.refresh_status()
            return
        self.mask_values = values
        self.region_text = "Regions: " + ", ".join(found)
        self.rebuild_mask_actors()
        self.update_tumor_location()

    def rebuild_mask_actors(self):
        """Redraw tumor surfaces, trimmed to the same cut as the brain."""
        for actors in self.mask_actors.values():
            for a in actors:
                self.plotter.remove_actor(a)
        self.mask_actors = {}
        if not self.mask_surfs or self.brain_grid is None:
            return

        nz = self.brain_grid.dimensions[2]
        k = self.cut_slider.value()
        zcut = (k - 1) * self.brain_grid.spacing[2]

        for lab, surf in self.mask_surfs.items():
            _, color, opacity, outline = REGIONS[lab]
            if k < nz:
                part = surf.clip_scalar(scalars="z", value=zcut, invert=True).extract_surface()
            else:
                part = surf
            if part.n_points == 0:
                continue
            actors = [self.plotter.add_mesh(part, color=color, opacity=opacity,
                                            smooth_shading=True)]
            if outline and not self.fast_mode.isChecked():  # outlines are costly to redraw
                actors.append(self.plotter.add_silhouette(
                    part, color="white", line_width=2))
            visible = self.checks[lab].isChecked()
            for a in actors:
                a.SetVisibility(bool(visible))
            self.mask_actors[lab] = actors
        self.plotter.render()

    def set_region_visible(self, label, on):
        for a in self.mask_actors.get(label, []):
            a.SetVisibility(bool(on))
        self.plotter.render()

    # ---------- brain atlas / region labels ----------
    def pick_atlas(self):
        label_path, _ = QFileDialog.getOpenFileName(
            self, "Pick the atlas label volume (e.g. SRI24 label map)", "",
            "NIfTI (*.nii *.nii.gz)")
        if not label_path:
            return
        names_path, _ = QFileDialog.getOpenFileName(
            self, "Pick the region names file (.txt). Cancel to skip.", "",
            "Text (*.txt *.csv *.tsv);;All files (*)")
        self.apply_atlas(label_path, names_path or None)

    def apply_atlas(self, label_path, names_path, quiet=False):
        if self.brain_grid is None:
            return
        try:
            import regions
            atlas = regions.load_atlas(
                label_path, names_path, self.scan_affine,
                self.brain_grid.dimensions, self.brain_grid.spacing)
        except Exception as e:
            self.atlas = None
            self.region_list.clear()
            if not quiet:
                QMessageBox.critical(self, "Could not load atlas", str(e))
            self.rebuild_region_labels()
            return

        self.atlas = atlas
        self.atlas_paths = (label_path, names_path)
        self.region_list.blockSignals(True)
        self.region_list.clear()
        entries = sorted(atlas["centroids"],
                         key=lambda rid: atlas["names"].get(rid, f"Region {rid}"))
        for rid in entries:
            item = QListWidgetItem(atlas["names"].get(rid, f"Region {rid}"))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            item.setData(Qt.UserRole, rid)
            self.region_list.addItem(item)
        self.region_list.blockSignals(False)
        self.show_labels.setEnabled(True)
        for b in (self.btn_all, self.btn_none):
            b.setEnabled(True)
        self.update_tumor_location()
        self.rebuild_region_labels()

    def set_all_regions(self, on):
        self.region_list.blockSignals(True)
        for i in range(self.region_list.count()):
            self.region_list.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked)
        self.region_list.blockSignals(False)
        self.rebuild_region_labels()

    def select_tumor_regions(self):
        self.region_list.blockSignals(True)
        for i in range(self.region_list.count()):
            item = self.region_list.item(i)
            near = item.data(Qt.UserRole) in self.tumor_overlap
            item.setCheckState(Qt.Checked if near else Qt.Unchecked)
        self.region_list.blockSignals(False)
        self.rebuild_region_labels()

    def update_tumor_location(self):
        self.tumor_overlap = {}
        self.tumor_text = ""
        if self.atlas is not None and self.mask_values is not None:
            tumor = self.mask_values > 0
            total = int(tumor.sum())
            ids, counts = np.unique(self.atlas["labels"][tumor], return_counts=True)
            keep = ids > 0
            ids, counts = ids[keep], counts[keep]
            order = np.argsort(counts)[::-1]
            self.tumor_overlap = {int(ids[i]): int(counts[i]) for i in order}
            if total and len(order):
                lines = [
                    f"  {self.atlas['names'].get(int(ids[i]), 'Region ' + str(int(ids[i])))}: "
                    f"{100.0 * counts[i] / total:.0f}%"
                    for i in order[:3]
                ]
                self.tumor_text = "Tumor overlaps:\n" + "\n".join(lines)
        self.btn_near.setEnabled(bool(self.tumor_overlap))
        self.refresh_status()

    def rebuild_region_labels(self):
        """Floating text at the center of each selected region (hidden above the cut)."""
        if self.atlas is None or not self.show_labels.isChecked() or self.brain_grid is None:
            try:
                self.plotter.remove_actor("region_labels")
            except Exception:
                pass
            self.plotter.render()
            return

        nz = self.brain_grid.dimensions[2]
        k = self.cut_slider.value()
        zcut = (k - 1) * self.brain_grid.spacing[2]
        points, names = [], []
        for i in range(self.region_list.count()):
            item = self.region_list.item(i)
            if item.checkState() != Qt.Checked:
                continue
            p = self.atlas["centroids"][item.data(Qt.UserRole)]
            if k < nz and p[2] > zcut:
                continue
            points.append(p)
            names.append(item.text())

        if not points:
            try:
                self.plotter.remove_actor("region_labels")
            except Exception:
                pass
        else:
            self.plotter.add_point_labels(
                np.array(points), names, font_size=11, text_color="white",
                point_size=7, point_color="cyan", render_points_as_spheres=True,
                shape_color="black", shape_opacity=0.5, always_visible=True,
                name="region_labels", reset_camera=False)
        self.plotter.render()

    # ---------- segmentation ----------
    def run_segmentation(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Pick a patient folder (needs t1ce, t1, t2, flair files)")
        if not folder:
            return
        self.btn_seg.setEnabled(False)
        self.worker = SegWorker(folder)
        self.worker.status.connect(lambda s: self.refresh_status(s))
        self.worker.done.connect(self.on_seg_done)
        self.worker.failed.connect(self.on_seg_failed)
        self.worker.start()
        self.refresh_status("Starting segmentation...")

    def on_seg_done(self, result):
        label, scores = result
        self.btn_seg.setEnabled(True)
        self.show_mask(label.astype(np.int32))
        if scores:
            self.dice_text = "Dice vs expert labels:\n" + "\n".join(
                f"  {name}: {value:.2f}" for name, value in scores.items())
        else:
            self.dice_text = "Dice: no expert 'seg' file found in folder."
        self.refresh_status()

    def on_seg_failed(self, message):
        self.btn_seg.setEnabled(True)
        self.refresh_status()
        QMessageBox.critical(self, "Segmentation failed", message)

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.wait(2000)
        self.plotter.close()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
