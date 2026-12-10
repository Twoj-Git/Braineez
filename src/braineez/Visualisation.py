from monai.transforms import (
    Compose,
    Flipd,
    ScaleIntensityRanged,
    Transposed,
)
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.ticker import MaxNLocator

# --------------------------------------------------------------------------- #
# Global
# --------------------------------------------------------------------------- #

VIEW_AXIS = {"coronal": -1, "sagittal": -2}  # axis collapsed by the MIP

# Per view: which entry of `spacing` (x, y, z) is the ROW / COLUMN pixel size of the MIP,
# plus the horizontal axis name. After the transforms the volume is (C, Z, X, Y):
#   coronal  = collapse Y -> image (Z, X)  rows=z, cols=x
#   sagittal = collapse X -> image (Z, Y)  rows=z, cols=y
# Axis names ASSUME a RAS+ input grid with the Flipd's below (patient Right on screen-left in
# the coronal view, Anterior on screen-right in the sagittal view). Edit if your data differ.
VIEW_GEOMETRY = {
    "coronal":  dict(row=2, col=0, xlabel="Right \u2192 Left (mm)",       label="Coronal"),
    "sagittal": dict(row=2, col=1, xlabel="Posterior \u2192 Anterior (mm)", label="Sagittal"),
}
YLABEL = "Inferior \u2192 Superior (mm)"

# --------------------------------------------------------------------------- #
# Transform
# --------------------------------------------------------------------------- #

def _get__visu_transfo(keys, pet_max):

    visu_transfo = Compose([
        Transposed(keys=keys, indices=[0, 3, 1, 2]),
        Flipd(keys=keys, spatial_axis=[0]),
        Flipd(keys=keys, spatial_axis=[1]),
        ScaleIntensityRanged(keys=["PET"], a_min=0, a_max=pet_max,
                             b_min=0, b_max=pet_max, clip=True)])

    return visu_transfo

# --------------------------------------------------------------------------- #
# Projections
# --------------------------------------------------------------------------- #
def _pet_mip(vol, axis) -> np.ndarray:
    """(C, D, H, W) -> 2D intensity MIP."""
    return vol[0].amax(dim=axis).cpu().numpy()


def _mask_mip(vol, axis) -> np.ndarray:
    """(C, D, H, W) -> 2D boolean MIP. Any channel > 0 counts (multi-channel safe)."""
    return (vol > 0).any(dim=0).any(dim=axis).cpu().numpy()


def _get_views(data, views=tuple(VIEW_AXIS)):
    return {
        view: (
            _pet_mip(data["PET"], VIEW_AXIS[view]),
            _mask_mip(data["MASK"], VIEW_AXIS[view])
        )
        for view in views}

# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def _extent_mm(shape, row_mm, col_mm):
    """imshow extent (left, right, bottom, top) in mm; with origin='upper' row 0 is the top,
    so the y axis runs from the bottom of the FOV (0) upwards = Inferior -> Superior."""
    h, w = shape
    return (0.0, w * col_mm, 0.0, h * row_mm)


def _draw_panel(ax, pet, extent, title, vmax, xlabel, mask=None,
                color=(1.0, 0.1, 0.1), alpha=0.35, cmap="Greys"):
    h, w = pet.shape
    col_mm = (extent[1] - extent[0]) / w
    row_mm = (extent[3] - extent[2]) / h

    # aspect="equal" + extent in mm => 1 mm is the same length on both axes: no stretching
    im = ax.imshow(pet, cmap=cmap, vmin=0, vmax=vmax, extent=extent, origin="upper",
                   aspect="equal", interpolation="bilinear")

    if mask is not None and mask.any():
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[..., :3] = to_rgb(color)
        overlay[..., 3] = mask * alpha                       # alpha only where the mask exists
        ax.imshow(overlay, extent=extent, origin="upper", aspect="equal",
                  interpolation="nearest")
        # crisp outline so the mask boundary stays readable on dark (high-uptake) pixels
        # x = (np.arange(w) + 0.5) * col_mm
        # y = (np.arange(h) + 0.5) * row_mm
        # ax.contour(x, y, mask[::-1].astype(float), levels=[0.5],
        #            colors=[color], linewidths=0.9)

    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    ax.tick_params(labelsize=7, length=3, color="0.5", labelcolor="0.3")
    for s in ax.spines.values():
        s.set_color("0.6")
        s.set_linewidth(0.6)
    return im


def plot_mips(views, spacing, alpha=0.35, mask_color=(1.0, 0.1, 0.1),
              pet_display_max=8.0, cmap="Greys",
              fig_height=10.0, max_width=16.0, suptitle=None):
    """
    views   : output of _get_views -> {'coronal': (pet2d, mask2d), 'sagittal': (...)}
    spacing : (sx, sy, sz) voxel size in mm along array axes (x, y, z) of the volume that was
              fed to the visualisation transforms (i.e. np.linalg.norm(affine[:3,:3], axis=0)).

    Layout: 1 x 4 (coronal PET | coronal + mask | sagittal PET | sagittal + mask).
    All panels share the same physical height (z), and each column's width is proportional to
    its physical width, so there is no dead whitespace and nothing is elongated or squished.
    """
    spacing = np.asarray(spacing, dtype=float)
    panels = [("coronal", False), ("coronal", True), ("sagittal", False), ("sagittal", True)]

    extents = {}
    for v in ("coronal", "sagittal"):
        g = VIEW_GEOMETRY[v]
        extents[v] = _extent_mm(views[v][0].shape, spacing[g["row"]], spacing[g["col"]])

    z_mm = extents["coronal"][3]
    ratios = [(extents[v][1] - extents[v][0]) / z_mm for v, _ in panels]   # width / height

    # Figure size from physical proportions, capped to max_width (head-only FOVs are wide)
    extra = 2.0 + 0.45 * (len(panels) - 1)          # y labels + colorbar + inter-panel gaps
    h = fig_height
    if sum(ratios) * h + extra > max_width:
        h = (max_width - extra) / sum(ratios)
    fig, axes = plt.subplots(
        1, len(panels), figsize=(sum(ratios) * h + extra, h + 1.2), sharey=True,
        gridspec_kw={"width_ratios": ratios}, layout="constrained")
    fig.set_facecolor("white")

    im = None
    for ax, (view, with_mask) in zip(axes, panels):
        pet, mask = views[view]
        g = VIEW_GEOMETRY[view]
        title = f"{g['label']} MIP" + ("  +  brain mask" if with_mask else "")
        im = _draw_panel(ax, pet, extents[view], title, pet_display_max, g["xlabel"],
                         mask=mask if with_mask else None,
                         color=mask_color, alpha=alpha, cmap=cmap)
    axes[0].set_ylabel(YLABEL, fontsize=8)

    cbar = fig.colorbar(im, ax=list(axes), location="right", shrink=0.55, pad=0.01, aspect=25)
    cbar.set_label("SUV", fontsize=9)
    cbar.ax.tick_params(labelsize=7)
    cbar.outline.set_edgecolor("0.6")

    if suptitle:
        fig.suptitle(suptitle, fontsize=12, fontweight="bold")
    return fig