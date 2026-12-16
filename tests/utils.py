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


def write_rotated_series(source_path: Path, rotation: np.ndarray, output_path: Path) -> Path:
    """Copy a DICOM series, rotating its geometry about the origin of the patient system.

    Only ``ImageOrientationPatient`` and ``ImagePositionPatient`` change, so the pixel data and
    the distance between slices are those of the source.

    Args:
        source_path (Path): Directory of the series to copy.
        rotation (np.ndarray): 3x3 rotation matrix applied to patient coordinates.
        output_path (Path): Directory to create for the rotated series.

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
        dataset.save_as(output_path / slice_path.name)
    return output_path


def sorted_slice_positions(series_path: Path) -> np.ndarray:
    """Read the position of every slice from the headers, ordered along the slice normal.

    The headers are read with pydicom alone, so that the result can serve as the expected
    geometry of an image read by ``resmip``.

    Args:
        series_path (Path): Directory of the DICOM series.

    Returns:
        np.ndarray: ``ImagePositionPatient`` of each slice in mm, of shape (slices, 3).
    """
    headers = [
        pydicom.dcmread(slice_path, stop_before_pixels=True) for slice_path in series_path.iterdir()
    ]
    cosines = np.array(headers[0].ImageOrientationPatient, dtype=float)
    slice_normal = np.cross(cosines[:3], cosines[3:])
    positions = np.array([header.ImagePositionPatient for header in headers], dtype=float)
    return positions[np.argsort(positions @ slice_normal)]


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
