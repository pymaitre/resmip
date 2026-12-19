"""Functions used by more than one test module."""

from pathlib import Path

import numpy as np
import pydicom

import resmip


def dicom_ct_path() -> Path:
    """Path of the test Dicom CT."""
    return Path(__file__).parent / "Dicom" / "IBSI1_CT_phantom" / "CT_00000"


def dicom_rtst_path() -> Path:
    """Path of the test Dicom RTst."""
    return Path(__file__).parent / "Dicom" / "IBSI1_CT_phantom" / "RTst_00000" / "DCM_RS_00060.dcm"


def dicom_rtst_path_with_hole() -> Path:
    """Path of the test Dicom RTst with a hole."""
    return (
        Path(__file__).parent / "Dicom" / "IBSI1_CT_phantom" / "RTst_00001" / "DCM_RS_with_hole.dcm"
    )


def ibsi_rtst_path() -> Path:
    """Path of the IBSI-compliant RT Structure mask."""
    return Path(__file__).parent / "Nifti" / "IBSI2_CT_phantom" / "mask" / "GTV-1.nii"


def coregistered_image_path(coregistration_metric) -> Path:
    """Path of the coregistered CT image used for testing."""
    return Path(__file__).parent / "Nifti" / "coregistered" / f"{coregistration_metric}.nii.gz"


def liver_dicom_seg() -> Path:
    """Path of a binary segmentation saved as DICOM SEG."""
    return Path(__file__).parent / "Dicom" / "liver" / "liver.dcm"


def fractional_liver_dicom_seg() -> Path:
    """Path of a fractional segmentation saved as DICOM SEG."""
    return Path(__file__).parent / "Dicom" / "liver" / "fractional_liver.dcm"


def fractional_highdicom_dicom_seg() -> Path:
    """Path of a fractional segmentation saved as DICOM SEG."""
    return Path(__file__).parent / "Dicom" / "liver" / "seg_image_ct_binary_fractional.dcm"


def overlap_highdicom_dicom_seg() -> Path:
    """Path of a fractional segmentation with two segments saved as DICOM SEG."""
    return Path(__file__).parent / "Dicom" / "liver" / "seg_image_ct_binary_overlap_correct.dcm"


def singleframe_highdicom_dicom_seg() -> Path:
    """Path of a binary single-frame segmentation saved as DICOM SEG."""
    return Path(__file__).parent / "Dicom" / "liver" / "seg_image_ct_binary_single_frame.dcm"


def siemens_mprage_path() -> Path:
    """Path of an MR series whose slice normal is oblique to every patient axis."""
    return Path(__file__).parent / "Dicom" / "siemens_mprage_0_dcm"


SAGITTAL_ROTATION = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
"""Rotation turning an axial series into a sagittal one."""

FEET_FIRST_ROTATION = np.diag([-1.0, 1.0, -1.0])
"""Rotation turning a head-first supine axial series into a feet-first supine one."""

PRONE_ROTATION = np.diag([-1.0, -1.0, 1.0])
"""Rotation turning a head-first supine axial series into a head-first prone one."""

IN_PLANE_ROTATION = np.array(
    [
        [np.cos(np.deg2rad(10)), -np.sin(np.deg2rad(10)), 0.0],
        [np.sin(np.deg2rad(10)), np.cos(np.deg2rad(10)), 0.0],
        [0.0, 0.0, 1.0],
    ]
)
"""Rotation of 10 degrees about patient z, which keeps an axial series axial.

Its matrix is not symmetric, so it exposes code that confuses the rows of a direction matrix
with its columns. The prone and feet-first matrices are symmetric and cannot.
"""

RECTANGLE_SLICE_INDEX = 5
"""Slice of the test rectangle, off the middle so that a reversed slice order is detected."""

RECTANGLE_CORNERS = np.array([[59.5, 39.5], [99.5, 39.5], [99.5, 69.5], [59.5, 69.5]])
"""(column, row) corners of the test rectangle, half a voxel outside its outermost voxels.

No voxel centre lies on the outline, so the expected mask does not depend on how a polygon
fill treats its boundary. The sides differ, so that a swap of rows and columns is detected.
"""


def rectangle_mask(slices_number: int, header: pydicom.Dataset) -> np.ndarray:
    """Create the mask enclosed by ``RECTANGLE_CORNERS`` on slice ``RECTANGLE_SLICE_INDEX``.

    Args:
        slices_number (int): Number of slices of the series.
        header (pydicom.Dataset): Header of any slice of the series.

    Returns:
        np.ndarray: Mask of shape (slices, rows, columns).
    """
    mask = np.zeros((slices_number, header.Rows, header.Columns), dtype=np.uint8)
    mask[RECTANGLE_SLICE_INDEX, 40:70, 60:100] = 1
    return mask


def write_rotated_series(
    source_path: Path,
    rotation: np.ndarray,
    output_path: Path,
    *,
    pixel_spacing: tuple[float, float] | None = None,
) -> Path:
    """Copy a DICOM series, rotating its geometry about the origin of the patient system.

    Only ``ImageOrientationPatient``, ``ImagePositionPatient`` and, if given, ``PixelSpacing``
    change, so the pixel data and the distance between slices are those of the source.

    Args:
        source_path (Path): Directory of the series to copy.
        rotation (np.ndarray): 3x3 rotation matrix applied to patient coordinates.
        output_path (Path): Directory to create for the rotated series.
        pixel_spacing (tuple[float, float] | None): Row spacing, then column spacing, in mm.
            If ``None``, the spacing of the source is kept.

    Returns:
        Path: ``output_path``.
    """
    output_path.mkdir()
    for slice_path in sorted(source_path.iterdir()):
        dataset = pydicom.dcmread(slice_path)
        cosines = np.array(dataset.ImageOrientationPatient, dtype=float).reshape(2, 3)
        position = np.array(dataset.ImagePositionPatient, dtype=float)
        dataset.ImageOrientationPatient = [
            pydicom.valuerep.format_number_as_ds(float(value))
            for value in (cosines @ rotation.T).ravel()
        ]
        dataset.ImagePositionPatient = [
            pydicom.valuerep.format_number_as_ds(float(value)) for value in rotation @ position
        ]
        if pixel_spacing is not None:
            dataset.PixelSpacing = list(pixel_spacing)
        dataset.save_as(output_path / slice_path.name)
    return output_path


def sorted_slice_headers(series_path: Path) -> list[pydicom.Dataset]:
    """Read the header of every slice with pydicom alone, ordered along the slice normal.

    Args:
        series_path (Path): Directory of the DICOM series.

    Returns:
        list[pydicom.Dataset]: Header of each slice, without pixel data.
    """
    headers = [
        pydicom.dcmread(slice_path, stop_before_pixels=True) for slice_path in series_path.iterdir()
    ]
    cosines = np.array(headers[0].ImageOrientationPatient, dtype=float)
    slice_normal = np.cross(cosines[:3], cosines[3:])
    return sorted(
        headers,
        key=lambda header: np.array(header.ImagePositionPatient, dtype=float) @ slice_normal,
    )


def sorted_slice_positions(series_path: Path) -> np.ndarray:
    """Read the position of every slice from the headers, ordered along the slice normal.

    The headers are read with pydicom alone, so that the result can serve as the expected
    geometry of an image read by ``resmip``.

    Args:
        series_path (Path): Directory of the DICOM series.

    Returns:
        np.ndarray: ``ImagePositionPatient`` of each slice in mm, of shape (slices, 3).
    """
    return np.array(
        [header.ImagePositionPatient for header in sorted_slice_headers(series_path)], dtype=float
    )


def patient_from_pixel_coordinates(
    header: pydicom.Dataset, pixel_coordinates: np.ndarray
) -> np.ndarray:
    """Convert pixel coordinates to patient coordinates with PS3.3 Equation C.7.6.2.1-1.

    Args:
        header (pydicom.Dataset): Header of the slice.
        pixel_coordinates (np.ndarray): (column, row) indices, of shape (points, 2).

    Returns:
        np.ndarray: Patient coordinates in mm, of shape (points, 3).
    """
    cosines = np.array(header.ImageOrientationPatient, dtype=float).reshape(2, 3)
    row_spacing, column_spacing = (float(spacing) for spacing in header.PixelSpacing)
    offsets = (pixel_coordinates * np.array([column_spacing, row_spacing])) @ cosines
    return np.array(header.ImagePositionPatient, dtype=float) + offsets


def pixel_from_patient_coordinates(
    header: pydicom.Dataset, patient_coordinates: np.ndarray
) -> np.ndarray:
    """Project patient coordinates on the axes of a slice.

    Args:
        header (pydicom.Dataset): Header of the slice.
        patient_coordinates (np.ndarray): Patient coordinates in mm, of shape (points, 3).

    Returns:
        np.ndarray: Column index, row index and signed distance from the slice plane in mm, of
            shape (points, 3).
    """
    row_cosine, column_cosine = np.array(header.ImageOrientationPatient, dtype=float).reshape(2, 3)
    row_spacing, column_spacing = (float(spacing) for spacing in header.PixelSpacing)
    slice_axes = np.column_stack(
        [
            row_cosine / column_spacing,
            column_cosine / row_spacing,
            np.cross(row_cosine, column_cosine),
        ]
    )
    return (patient_coordinates - np.array(header.ImagePositionPatient, dtype=float)) @ slice_axes


def write_contour_rtstruct(contour: np.ndarray, roi_name: str, output_path: Path) -> Path:
    """Write one ``CLOSED_PLANAR`` contour with pydicom alone.

    Only the elements needed to locate the contour are written, so the file is not conformant.
    Coordinates keep the 16 characters allowed for a Decimal String.

    Args:
        contour (np.ndarray): Patient coordinates in mm, of shape (points, 3).
        roi_name (str): Name of the ROI.
        output_path (Path): File to write.

    Returns:
        Path: ``output_path``.
    """
    contour_item = pydicom.Dataset()
    contour_item.ContourGeometricType = "CLOSED_PLANAR"
    contour_item.NumberOfContourPoints = len(contour)
    contour_item.ContourData = [
        pydicom.valuerep.format_number_as_ds(float(coordinate)) for coordinate in contour.ravel()
    ]
    roi_contour = pydicom.Dataset()
    roi_contour.ReferencedROINumber = 1
    roi_contour.ContourSequence = [contour_item]
    structure_set_roi = pydicom.Dataset()
    structure_set_roi.ROINumber = 1
    structure_set_roi.ROIName = roi_name
    dataset = pydicom.Dataset()
    dataset.Modality = "RTSTRUCT"
    dataset.StructureSetROISequence = [structure_set_roi]
    dataset.ROIContourSequence = [roi_contour]
    dataset.save_as(output_path, implicit_vr=True, little_endian=True)
    return output_path


def generate_dummy_segmentation(mask: np.ndarray):
    """Generate dummy segmentation from mask array."""
    return resmip.Segmentation.from_array(
        mask,
        spacing=(1, 1, 1),
        origin=(0, 0, 0),
        direction=(1, 0, 0, 0, 1, 0, 0, 0, 1),
        name="dummy",
        segmentation_type=resmip.SegmentationType.fractional,
    )
