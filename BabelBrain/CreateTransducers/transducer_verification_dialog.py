import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from GUIComponents.AppStyle import style_nav_toolbar
from GUIComponents.pyvista_navigation_toolbar import PyVistaNavigationToolbar

# Acoustic slice planes: (horizontal axis, vertical axis, axis the plane cuts)
ACOUSTIC_PLANES = {"XZ": ("x", "z", "y"), "YZ": ("y", "z", "x"), "XY": ("x", "y", "z")}


def get_acoustic_plane(acoustic_data, grid_info, plane):
    """
    Slice in plane (XZ, YZ or XY) of acoustic_data, ordered (z, y, x): XZ and YZ through the middle of the
    domain, XY at the depth of the maximum amplitude. Returns the coordinates (m) of each axis, the cut axis
    reduced to the slice position, and the amplitudes ordered (x, y, z) with a length 1 cut axis
    """
    field = np.abs(acoustic_data).T
    coords = {axis: np.linspace(grid_info[f"{axis}fmin"], grid_info[f"{axis}fmax"], n) for axis, n in zip("xyz", field.shape)}
    cut = ACOUSTIC_PLANES[plane][2]
    cut_index = "xyz".index(cut)
    index = np.unravel_index(field.argmax(), field.shape)[2] if cut == "z" else field.shape[cut_index] // 2
    coords[cut] = coords[cut][index:index + 1]
    return coords, np.take(field, [index], axis=cut_index)


class PyVistaPlotWidget(QWidget):
    def __init__(
        self,
        tx,
        grid_info,
        acoustic_data,
        show_sub_elements=False,
        focal_spot=None,
        focal_spot_label="Focal Spot",
        outplane_z=None,
        element_subsets=None,
        parent=None,
    ):
        super().__init__(parent)

        self.setMinimumSize(400, 350)
        self.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents,
            False,
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.setWindowModality(Qt.WindowModality.WindowModal)

        self.plotter = QtInteractor(
            parent=self,
            off_screen=False,
            auto_update=False,
        )

        layout.addWidget(self.plotter.interactor)

        self.plotter.interactor.setEnabled(True)
        self.plotter.interactor.setFocusPolicy(
            Qt.FocusPolicy.StrongFocus
        )
        self.plotter.interactor.setMouseTracking(True)

        self.acoustic_slice_checkbox = QCheckBox("Show Acoustic Slice")
        self.acoustic_slice_checkbox.setChecked(False)
        self.acoustic_slice_checkbox.toggled.connect(
            self._toggle_acoustic_slice
        )

        self._full_grid_bounds = tuple(grid_info[key] * 1e3 for key in ("xfmin", "xfmax", "yfmin", "yfmax", "zfmin", "zfmax"))

        # Full acoustic field (z, y, x), shown as one slice plane at a time
        self._acoustic_data, self._grid_info, self.acoustic_actor = acoustic_data, grid_info, None
        self.set_acoustic_plane("XZ")

        # Rename variables for annular txs
        if "RingFaceDisplay" in tx:
            tx["FaceDisplay"], tx["VertDisplay"] = self._combine_ring_displays(tx)

        faces = np.hstack((
            np.full((tx["FaceDisplay"].shape[0], 1), 4, dtype=np.int64,),
            np.asarray(tx["FaceDisplay"], dtype=np.int64,),
        ))

        mesh = pv.PolyData(np.asarray(tx["VertDisplay"] * 1e3), faces,)

        tx_bounds = np.array(mesh.bounds)
        # Points the view must include: the transducer and origin always, markers only while visible
        self._base_points = np.vstack([np.array(tx_bounds).reshape(3, 2).T, np.zeros(3)])
        self._marker_points = {}

        display_sub_elems = {}
        if show_sub_elements:
            display_sub_elems['show_edges'] = True
            display_sub_elems['edge_color'] = "black"
            display_sub_elems['line_width'] = 1

        self.tx_actor = self.plotter.add_mesh(
            mesh,
            color="venetian_red",
            label="Transducer Elements",
            **display_sub_elems,
        )
        # Element subsets ({name: [first, last]}) that can be shown on their own, with the first mesh face of each element
        # (rings of annular arrays have different numbers of faces, other elements all have the same number)
        self._element_subsets = element_subsets or {}
        self._tx_mesh, self._tx_display, self._subset_actor = mesh, display_sub_elems, None
        if "RingFaceDisplay" in tx:
            self._element_face_starts = np.cumsum([0] + [len(ring_faces) for ring_faces in tx["RingFaceDisplay"]])
        else:
            self._element_face_starts = np.arange(len(tx["elemcenter"]) + 1) * (mesh.n_cells // len(tx["elemcenter"]))

        self.plotter.add_points(
            np.array([[0.0, 0.0, 0.0]]),
            color="k",
            point_size=15,
            render_points_as_spheres=True,
            label="Origin",
        )

        self.focal_spot_actor = None
        if focal_spot is not None:
            focal_spot_mm = np.asarray(focal_spot, dtype=float) * 1e3
            self._marker_points['focal_spot'] = focal_spot_mm.reshape(1, 3)
            self.focal_spot_actor = self.plotter.add_points(
                focal_spot_mm.reshape(1, 3),
                color="limegreen",
                point_size=15,
                render_points_as_spheres=True,
                label=focal_spot_label,
            )

        # Out-plane (edge of the device) drawn as a translucent surface spanning the transducer
        self.outplane_actor = None
        if outplane_z is not None:
            outplane_z_mm = outplane_z * 1e3
            x_size = (tx_bounds[1] - tx_bounds[0]) * 1.1
            y_size = (tx_bounds[3] - tx_bounds[2]) * 1.1
            outplane = pv.Plane(
                center=(
                    (tx_bounds[0] + tx_bounds[1]) / 2,
                    (tx_bounds[2] + tx_bounds[3]) / 2,
                    outplane_z_mm,
                ),
                direction=(0, 0, 1),
                i_size=x_size,
                j_size=y_size,
            )
            self._marker_points['outplane'] = np.array(outplane.bounds).reshape(3, 2).T
            self.outplane_actor = self.plotter.add_mesh(
                outplane,
                color="steelblue",
                opacity=0.35,
                label="Out-plane",
            )

        # Legend entries as (actor, label, color), actor None means always shown.
        # Markers are only listed if they exist (flat types have no focal spot)
        self._legend_entries = [
            (None, "Transducer Elements", "venetian_red"),
            (None, "Origin", "k"),
        ]
        if self.focal_spot_actor is not None:
            self._legend_entries.append((self.focal_spot_actor, focal_spot_label, "limegreen"))
        if self.outplane_actor is not None:
            self._legend_entries.append((self.outplane_actor, "Out-plane", "steelblue"))
        self._update_legend()

        # Element subset selector, placed by the dialog in the title row so the toolbar keeps its width
        if self._element_subsets:
            self.subset_combo = QComboBox()
            self.subset_combo.addItems(["All Elements", *self._element_subsets])
            self.subset_combo.currentTextChanged.connect(self._show_subset)

        self._set_xz_view()

        self.plotter.render()

        # Add a Matplotlib-style navigation toolbar below the PyVista view.
        self.nav_toolbar = style_nav_toolbar(
            PyVistaNavigationToolbar(
                self.plotter,
                home_callback=self._set_xz_view,
                parent=self,
            )
        )

        toolbar_spacer = QWidget(self.nav_toolbar)
        toolbar_spacer.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        self.nav_toolbar.addWidget(toolbar_spacer)

        # Marker visibility toggles, only shown when the marker exists
        if self.focal_spot_actor is not None:
            self.focal_spot_checkbox = QCheckBox(f"Show {focal_spot_label}")
            self.focal_spot_checkbox.setChecked(True)
            self.focal_spot_checkbox.toggled.connect(
                lambda checked: self._toggle_actor(self.focal_spot_actor, checked)
            )
            self.nav_toolbar.addWidget(self.focal_spot_checkbox)

        if self.outplane_actor is not None:
            self.outplane_checkbox = QCheckBox("Show Out-plane")
            self.outplane_checkbox.setChecked(True)
            self.outplane_checkbox.toggled.connect(
                lambda checked: self._toggle_actor(self.outplane_actor, checked)
            )
            self.nav_toolbar.addWidget(self.outplane_checkbox)

        self.nav_toolbar.addWidget(self.acoustic_slice_checkbox)

        layout.addWidget(self.nav_toolbar)

    @staticmethod
    def _combine_ring_displays(tx):
        combined_face_display = None
        prev_vert_index = 0
        for index in range(len(tx["RingFaceDisplay"])):
            if index == 0:
                combined_face_display = tx["RingFaceDisplay"][index]
            else:
                temp_arr = tx["RingFaceDisplay"][index] + prev_vert_index
                combined_face_display = np.vstack([combined_face_display, temp_arr])

            prev_vert_index = int(np.prod(combined_face_display.shape))

        combined_vert_display = np.vstack(tx['RingVertDisplay'])

        return combined_face_display, combined_vert_display

    # --- Nice-bounds rounding helpers ---------------------------------

    @staticmethod
    def _nice_tick_step(axis_range, target_ticks=5):
        """Pick a human-friendly tick spacing (1/2/5 x power of 10) for
        a given axis range, similar to matplotlib's default locator."""
        if axis_range <= 0:
            return 1.0

        raw_step = axis_range / target_ticks
        magnitude = 10 ** np.floor(np.log10(raw_step))
        residual = raw_step / magnitude

        if residual < 1.5:
            nice_residual = 1
        elif residual < 3:
            nice_residual = 2
        elif residual < 7:
            nice_residual = 5
        else:
            nice_residual = 10

        return nice_residual * magnitude

    def _round_bounds_to_nice(self, bounds, target_ticks=5):
        """Expand each axis of `bounds` outward (mins floor, maxs ceil)
        to the nearest nice step, so both the box edges and the tick
        values land on the same clean numbers. Never shrinks/clips."""
        xmin, xmax, ymin, ymax, zmin, zmax = bounds

        x_step = self._nice_tick_step(xmax - xmin, target_ticks)
        y_step = self._nice_tick_step(ymax - ymin, target_ticks)
        z_step = self._nice_tick_step(zmax - zmin, target_ticks)

        rounded_bounds = (
            np.floor(xmin / x_step) * x_step,
            np.ceil(xmax / x_step) * x_step,
            np.floor(ymin / y_step) * y_step,
            np.ceil(ymax / y_step) * y_step,
            np.floor(zmin / z_step) * z_step,
            np.ceil(zmax / z_step) * z_step,
        )

        return rounded_bounds, (x_step, y_step, z_step)

    def _current_bounds_and_steps(self, target_ticks=5):
        """Raw (pre-rounding) bounds for the current display state --
        full grid if the acoustic slice is visible, otherwise the
        transducer's own bounds with z matched to max(x_range, y_range)
        -- then expanded to nice tick-aligned bounds."""
        if self.acoustic_slice_checkbox.isChecked():
            bounds = self._full_grid_bounds
        else:
            xmin, xmax, ymin, ymax, zmin, zmax = self._visible_tx_bounds()
            x_range = xmax - xmin
            y_range = ymax - ymin

            z_range_target = max(x_range, y_range, zmax - zmin)
            z_center = (zmin + zmax) / 2
            half = z_range_target / 2

            bounds = (xmin, xmax, ymin, ymax, z_center - half, z_center + half)

        return self._round_bounds_to_nice(bounds, target_ticks)

    # -------------------------------------------------------------------

    def _refresh_bounds_and_camera(self):
        bounds, (x_step, y_step, z_step) = self._current_bounds_and_steps()

        xmin, xmax, ymin, ymax, zmin, zmax = bounds
        n_xlabels = max(2, round((xmax - xmin) / x_step) + 1)
        n_ylabels = max(2, round((ymax - ymin) / y_step) + 1)
        n_zlabels = max(2, round((zmax - zmin) / z_step) + 1)

        self.plotter.remove_bounds_axes()
        self.plotter.show_bounds(
            bounds=bounds,
            grid="back",
            all_edges=True,
            location="outer",
            xtitle="X (mm)",
            ytitle="Y (mm)",
            ztitle="Z (mm)",
            fmt="%.0f",
            n_xlabels=n_xlabels,
            n_ylabels=n_ylabels,
            n_zlabels=n_zlabels,
        )
        self.plotter.reset_camera(bounds=bounds)

    def _set_xz_view(self):
        """Flat xz projection with X increasing from left to right."""
        self.plotter.view_xz(negative=True)
        self.plotter.camera.up = (0, 0, -1)
        self._refresh_bounds_and_camera()
        self.plotter.render()
        if hasattr(self, "nav_toolbar"):
            self.nav_toolbar.push_current_view()

    def _toggle_acoustic_slice(self, checked):
        self.acoustic_actor.SetVisibility(checked)
        self._refresh_bounds_and_camera()
        self.plotter.render()
        if hasattr(self, "nav_toolbar"):
            self.nav_toolbar.push_current_view()

    def set_acoustic_plane(self, plane):
        """Show the acoustic slice in plane (XZ, YZ or XY), keeping whether it is visible"""
        coords, values = get_acoustic_plane(self._acoustic_data, self._grid_info, plane)
        if self.acoustic_actor is not None:
            self.plotter.remove_actor(self.acoustic_actor, render=False)
        grid = pv.StructuredGrid(*np.meshgrid(*(coords[axis] * 1e3 for axis in "xyz"), indexing="ij"))
        self.acoustic_actor = self.plotter.add_mesh(grid, scalars=values.ravel(order="F"), show_scalar_bar=False, opacity=0.9, cmap=plt.cm.jet)
        self.acoustic_actor.SetVisibility(self.acoustic_slice_checkbox.isChecked())
        self.plotter.render()

    def _visible_tx_bounds(self):
        """Bounds of the transducer and origin, plus any markers currently visible."""
        actors = {'focal_spot': self.focal_spot_actor, 'outplane': self.outplane_actor}
        points = [self._base_points] + [
            pts for key, pts in self._marker_points.items()
            if actors[key].GetVisibility()
        ]
        points = np.vstack(points)
        mins = points.min(axis=0)
        maxs = points.max(axis=0)
        return (mins[0], maxs[0], mins[1], maxs[1], mins[2], maxs[2])

    def _update_legend(self):
        """Rebuild the legend so it only lists items that are currently visible."""
        labels = [
            [label, color]
            for actor, label, color in self._legend_entries
            if actor is None or actor.GetVisibility()
        ]
        self.plotter.remove_legend(render=False)
        self.plotter.add_legend(
            labels=labels,
            size=(0.2, 0.04 * len(labels)),
            face="rectangle",
            border=True,
            loc="upper left",
        )

    def _show_subset(self, name):
        """Show only the elements of the selected subset, all elements if none is selected"""
        if self._subset_actor is not None:
            self.plotter.remove_actor(self._subset_actor, render=False)
            self._subset_actor = None
        self.tx_actor.SetVisibility(name not in self._element_subsets)
        if name in self._element_subsets:
            first, last = self._element_subsets[name]
            cells = np.arange(self._element_face_starts[first], self._element_face_starts[last + 1])
            self._subset_actor = self.plotter.add_mesh(self._tx_mesh.extract_cells(cells), color="venetian_red", **self._tx_display)
        self.plotter.render()

    def _toggle_actor(self, actor, checked):
        actor.SetVisibility(checked)
        self._update_legend()
        self._refresh_bounds_and_camera()
        self.plotter.render()
        if hasattr(self, "nav_toolbar"):
            self.nav_toolbar.push_current_view()

    def closeEvent(self, event):
        self.plotter.close()
        super().closeEvent(event)


class PlotWidget(QWidget):
    """Matplotlib canvas with a toolbar docked inside the bottom edge."""

    def __init__(self, canvas, parent=None):
        super().__init__(parent)

        self.canvas = canvas
        self.toolbar = style_nav_toolbar(NavigationToolbar2QT(canvas, self))

        self.toolbar.setMovable(False)
        self.toolbar.setFloatable(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        layout.addWidget(self.canvas, stretch=1)
        layout.addWidget(self.toolbar)

        self.setMinimumSize(400, 350)


class TransducerVerificationDialog(QDialog):
    def __init__(
        self,
        tx_data,
        acoustic_data,
        grid_info,
        focal_spot=None,
        focal_spot_label="Focal Spot",
        outplane_z=None,
        element_subsets=None,
        parent=None,
    ):
        super().__init__(parent)

        self._acoustic_data, self._grid_info = acoustic_data, grid_info

        self.setWindowTitle(
            "Please verify transducer geometry/performance"
        )

        self.resize(1200, 700)
        self.setMinimumSize(1100, 600) # wide enough for every geometry toolbar checkbox

        main_layout = QVBoxLayout(self)
        plots_layout = QHBoxLayout()
        # Both titles share the height of the selectors in them so the plotting areas stay aligned
        self._title_height = QComboBox().sizeHint().height()

        self.geometry_plot = PyVistaPlotWidget(
            tx=tx_data,
            grid_info=grid_info,
            acoustic_data=acoustic_data,
            focal_spot=focal_spot,
            focal_spot_label=focal_spot_label,
            outplane_z=outplane_z,
            element_subsets=element_subsets,
        )
        self.image_canvas = self._create_image_plot()

        # Acoustic slice plane selector, for both the water sim plot and the slice in the geometry view
        self.plane_combo = QComboBox()
        for plane in ACOUSTIC_PLANES:
            self.plane_combo.addItem(f"{plane} Slice", plane)
        self.plane_combo.currentIndexChanged.connect(lambda: self._set_acoustic_plane(self.plane_combo.currentData()))
        self._set_acoustic_plane("XZ")

        geometry_container = self._wrap_widget(self.geometry_plot, "Transducer Geometry", getattr(self.geometry_plot, "subset_combo", None))

        (image_container, self.image_plot_widget) = self._wrap_plot(
            self.image_canvas,
            "Acoustics Water Sim",
            self.plane_combo,
        )

        # Keep the two toolbar rows identical in height so the actual
        # PyVista and Matplotlib plotting areas receive the same height.
        toolbar_height = max(
            self.geometry_plot.nav_toolbar.sizeHint().height(),
            self.image_plot_widget.toolbar.sizeHint().height(),
        )
        self.geometry_plot.nav_toolbar.setFixedHeight(toolbar_height)
        self.image_plot_widget.toolbar.setFixedHeight(toolbar_height)

        plots_layout.addWidget(geometry_container, stretch=1)
        plots_layout.addWidget(image_container, stretch=1)

        main_layout.addLayout(plots_layout, stretch=1)
        main_layout.addSpacing(10)

        continue_label = QLabel(
            "If transducer geometry and performance look accurate, "
            "press continue to complete transducer creation."
        )
        continue_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        continue_label.setWordWrap(True)

        main_layout.addWidget(continue_label)

        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )

        continue_button = self.button_box.button(
            QDialogButtonBox.StandardButton.Ok
        )
        continue_button.setText("Continue")

        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)

        main_layout.addWidget(self.button_box)

        self.ensurePolished()
        main_layout.activate()

        self.image_canvas.draw()

    def _wrap_plot(self, canvas, title, title_widget=None):
        plot_widget = PlotWidget(canvas)
        return self._wrap_widget(plot_widget, title, title_widget), plot_widget

    def _wrap_widget(self, widget, title, title_widget=None):
        container = QWidget()

        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        title_label = QLabel(title)
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        font = title_label.font()
        font.setBold(True)
        title_label.setFont(font)
        title_label.setMinimumHeight(self._title_height)

        # Title stays centred, an optional widget (element subset or slice plane selector) sits on its right
        title_row = QGridLayout()
        title_row.addWidget(title_label, 0, 0)
        if title_widget is not None:
            title_row.addWidget(title_widget, 0, 0, Qt.AlignmentFlag.AlignRight)
        layout.addLayout(title_row)
        layout.addWidget(widget, stretch=1)

        return container

    def _create_image_plot(self):
        figure = Figure(
            figsize=(2, 4),
            tight_layout=True,
        )
        canvas = FigureCanvasQTAgg(figure)

        # Image filled in by _set_acoustic_plane
        self._image_axes = figure.add_subplot(111)
        self._image = self._image_axes.imshow(np.zeros((2, 2)), cmap=plt.cm.jet, vmin=0, vmax=1)

        figure.colorbar(
            self._image,
            ax=self._image_axes,
            label="Normalized Amplitude",
        )

        return canvas

    def _set_acoustic_plane(self, plane):
        """Show the acoustic slice in plane (XZ, YZ or XY) in the water sim plot and the geometry view"""
        coords, values = get_acoustic_plane(self._acoustic_data, self._grid_info, plane)
        horizontal, vertical, cut = ACOUSTIC_PLANES[plane]
        image = np.squeeze(values, axis="xyz".index(cut)).T # rows along the vertical axis, row 0 drawn at the top
        h, v = coords[horizontal] * 1e3, coords[vertical] * 1e3
        if vertical == "z": # z increases downwards, away from the transducer, as in the geometry view
            extent = (h[0], h[-1], v[-1], v[0])
        else: # y increases upwards
            image, extent = image[::-1], (h[0], h[-1], v[0], v[-1])
        self._image.set_data(image / image.max())
        self._image.set_extent(extent)
        self._image_axes.set_xlabel(f"{horizontal.upper()} (mm)")
        self._image_axes.set_ylabel(f"{vertical.upper()} (mm)")
        self._image_axes.set_title(f"{cut.upper()} = {coords[cut][0] * 1e3:.1f} mm")
        self.image_canvas.draw_idle()
        self.geometry_plot.set_acoustic_plane(plane)
