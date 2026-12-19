"""Test module for rt_structure.py."""

# pylint: disable=W0621

import logging
from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from dicom_validator.validator.validation_result import DicomTag, ErrorCode

import resmip
from resmip.image import DicomModality
from resmip.segmentation import RTStructureSet, Segmentation

from .utils import (
    FEET_FIRST_ROTATION,
    IN_PLANE_ROTATION,
    PRONE_ROTATION,
    RECTANGLE_CORNERS,
    RECTANGLE_SLICE_INDEX,
    dicom_ct_path,
    dicom_rtst_path,
    ibsi_rtst_path,
    patient_from_pixel_coordinates,
    pixel_from_patient_coordinates,
    rectangle_mask,
    siemens_mprage_path,
    sorted_slice_headers,
    sorted_slice_positions,
    write_contour_rtstruct,
    write_rotated_series,
)

TEST_RTST_SIZE = (204, 201, 60)
"""Size of the test RT Structure."""
TEST_RTST_SPACING = (0.97699999809265, 0.97699999809265, 2.9999999999998486)
"""Spacing of the test RT Structure."""


def assert_required_tags_in_dicom_rtstruct(dataset: pydicom.Dataset):
    """Check if all required fields for DICOM RTSTRUCT are present."""
    assert dataset.file_meta.MediaStorageSOPClassUID == "1.2.840.10008.5.1.4.1.1.481.3"
    assert dataset.file_meta.TransferSyntaxUID is not None

    assert dataset.SOPClassUID == "1.2.840.10008.5.1.4.1.1.481.3"
    assert dataset.SOPInstanceUID is not None
    assert dataset.Modality == "RTSTRUCT"
    for mandatory_uid in ("SeriesInstanceUID", "StudyInstanceUID", "PatientID"):
        assert hasattr(dataset, mandatory_uid)


def test_read_dicom_structure_set(mock_dicom_image: resmip.Image):
    """Read a dicom rtst file."""
    structure_name = "GTV-1"
    rtst = RTStructureSet().read(
        dicom_rtst_path(), structure_names=[structure_name], reference_image=mock_dicom_image
    )
    assert len(rtst) == 1
    assert rtst[structure_name].name == structure_name


def test_read_dicom_structure_set_function(mock_dicom_image: resmip.Image):
    """Read a dicom rtst file using the function in __init__.py."""
    structure_name = "GTV-1"
    rtst = resmip.read_structure_set(
        dicom_rtst_path(), structure_names=[structure_name], reference_image=mock_dicom_image
    )
    reference_rtst = RTStructureSet.read(
        dicom_rtst_path(), structure_names=[structure_name], reference_image=mock_dicom_image
    )
    assert len(rtst) == len(reference_rtst)
    structure = rtst[structure_name]
    reference_structure = reference_rtst[structure_name]
    assert structure.name == reference_structure.name
    assert structure.size == reference_structure.size
    assert structure.spacing == reference_structure.spacing
    assert structure.origin == reference_structure.origin
    assert structure.direction == reference_structure.direction
    assert np.all(structure.numpy() == reference_structure.numpy())


@pytest.mark.parametrize("regex", [True, False])
def test_read_dicom_structure_set_regex(regex, mock_dicom_image: resmip.Image):
    """Read a dicom rtst file with a regular expression match."""
    structure_name = r"[A-Z]TV-\d+"
    rtst = RTStructureSet.read(
        dicom_rtst_path(),
        structure_names=[structure_name],
        reference_image=mock_dicom_image,
        regex=regex,
    )
    if regex is True:
        assert len(rtst) == 1
        structure_name = "GTV-1"
        assert rtst[structure_name].name == structure_name
    else:
        assert len(rtst) == 0


def test_create_structure_set_from_segmentation(mock_dicom_segmentation: Segmentation):
    """Create a RT Structure Set from a single Segmentation."""
    rtst = RTStructureSet([mock_dicom_segmentation])
    assert len(rtst) == 1
    assert list(rtst.keys()) == [mock_dicom_segmentation.name]
    assert list(rtst.values()) == [mock_dicom_segmentation]
    assert rtst.modality == DicomModality.rtstruct.value


@pytest.mark.parametrize("extension", ["nii", "nii.gz"])
def test_write_nifti_structure_set(extension, mock_dicom_segmentation: Segmentation, tmp_path):
    """Create a RT Structure Set from a single Segmentation."""
    rtst_path = tmp_path / f"{mock_dicom_segmentation.name}.{extension}"
    rtst = RTStructureSet([mock_dicom_segmentation])
    rtst.write([rtst_path])

    saved_structure = sitk.ReadImage(rtst_path)
    np.testing.assert_array_equal(
        mock_dicom_segmentation.numpy(), sitk.GetArrayFromImage(saved_structure)
    )


def test_write_dicom_structure_set(
    mock_dicom_image: resmip.Image, mock_dicom_segmentation: Segmentation, tmp_path
):
    """Create a dicom RT Structure Set from a single segmentation."""
    rtst_path = tmp_path / "rtst.dcm"
    mock_dicom_segmentation.write(
        rtst_path, modality=DicomModality.rtstruct, reference_image_path=dicom_ct_path()
    )

    rtst_set_path = tmp_path / "rtst_set.dcm"
    rtst = RTStructureSet([mock_dicom_segmentation])
    rtst.write(rtst_set_path, reference_image_path=dicom_ct_path())

    rtst_mask = Segmentation.read(
        rtst_path, structure_name=mock_dicom_segmentation.name, reference_image=mock_dicom_image
    )
    rtst_set_mask = Segmentation.read(
        rtst_set_path, structure_name=mock_dicom_segmentation.name, reference_image=mock_dicom_image
    )
    assert rtst_mask == rtst_set_mask
    assert pydicom.dcmread(rtst_path).Modality == "RTSTRUCT"
    assert pydicom.dcmread(rtst_set_path).Modality == "RTSTRUCT"


def test_write_dicom_segmentation_rtst(
    mock_dicom_image: resmip.Image, mock_dicom_segmentation: Segmentation, tmp_path
):  # pylint: disable=R0914
    """Create a RT Structure Set from a single Segmentation."""
    rtst_path = tmp_path / "rtst.dcm"
    rtst = RTStructureSet([mock_dicom_segmentation])
    rtst.write(rtst_path, reference_image_path=dicom_ct_path())

    original_structure = pydicom.dcmread(dicom_rtst_path())
    saved_structure = pydicom.dcmread(rtst_path)

    comparison_keys = [
        "SOPClassUID",
        "Modality",
        "PatientName",
        "PatientID",
        "PatientBirthDate",
        "PatientSex",
        "PatientWeight",
        "StudyInstanceUID",
    ]
    for key in comparison_keys:
        assert original_structure[key] == saved_structure[key]
    for x, y in zip(  # pylint: disable=C0103
        original_structure["ReferencedFrameOfReferenceSequence"],
        saved_structure["ReferencedFrameOfReferenceSequence"],
    ):
        assert x["FrameOfReferenceUID"] == y["FrameOfReferenceUID"]
        for xx, yy in zip(  # pylint: disable=C0103
            x["RTReferencedStudySequence"], y["RTReferencedStudySequence"]
        ):
            assert xx["ReferencedSOPInstanceUID"] == yy["ReferencedSOPInstanceUID"]
            for xxx, yyy in zip(xx["RTReferencedSeriesSequence"], yy["RTReferencedSeriesSequence"]):
                assert xxx["SeriesInstanceUID"] == yyy["SeriesInstanceUID"]
                xxx_ids = {a["ReferencedSOPInstanceUID"].value for a in xxx["ContourImageSequence"]}
                yyy_ids = {a["ReferencedSOPInstanceUID"].value for a in yyy["ContourImageSequence"]}
                assert xxx_ids == yyy_ids
    for x, y in zip(  # pylint: disable=C0103
        original_structure["StructureSetROISequence"], saved_structure["StructureSetROISequence"]
    ):
        assert x["ROINumber"] == y["ROINumber"]
        assert x["ReferencedFrameOfReferenceUID"] == y["ReferencedFrameOfReferenceUID"]
        assert x["ROIName"] == y["ROIName"]

    original_mask = Segmentation.read(
        dicom_rtst_path(),
        structure_name=mock_dicom_segmentation.name,
        reference_image=mock_dicom_image,
    )
    saved_mask = Segmentation.read(
        rtst_path, structure_name=mock_dicom_segmentation.name, reference_image=mock_dicom_image
    )
    assert original_mask == saved_mask
    assert np.all(original_mask.numpy() == saved_mask.numpy())


def test_write_dicom_structure_with_hole(
    mock_dicom_image: resmip.Image, mock_dicom_segmentation: Segmentation, tmp_path
):
    """Write a structure with a hole inside."""
    rtst_path = tmp_path / "rtst.dcm"
    RTStructureSet([mock_dicom_segmentation]).write(rtst_path, reference_image_path=dicom_ct_path())
    structure = Segmentation.read(
        rtst_path, structure_name=mock_dicom_segmentation.name, reference_image=mock_dicom_image
    )
    assert structure.numpy().sum() == mock_dicom_segmentation.numpy().sum()
    assert np.all(structure.numpy() == mock_dicom_segmentation.numpy())


def test_write_dicom_structure_set_without_reference(
    mock_dicom_segmentation: Segmentation, tmp_path
):
    """Create a RT Structure Set from a single RT Structure without a reference image."""
    rtst_path = tmp_path / "rtst.dcm"
    rtst = RTStructureSet([mock_dicom_segmentation])
    with pytest.raises(ValueError):
        rtst.write(rtst_path)


@pytest.mark.parametrize("set_description", [True, False])
def test_write_dicom_structure_set_description(
    set_description, mock_dicom_segmentation: Segmentation, tmp_path
):
    """Create a dicom RT Structure Set setting the series description."""
    rtst_path = tmp_path / "rtst.dcm"
    if set_description:
        reference_description = "Structure_Description"
        mock_dicom_segmentation.write(
            rtst_path,
            modality=DicomModality.rtstruct.value,
            reference_image_path=dicom_ct_path(),
            series_description=reference_description,
        )
    else:
        reference_description = ""
        mock_dicom_segmentation.write(
            rtst_path, modality=DicomModality.rtstruct.value, reference_image_path=dicom_ct_path()
        )
    saved_dataset = pydicom.dcmread(rtst_path)
    series_description = saved_dataset["SeriesDescription"].value
    assert series_description == reference_description
    assert_required_tags_in_dicom_rtstruct(saved_dataset)


def test_read_dicom_structure_set_all_structures(mock_dicom_image: resmip.Image):
    """Read all structures from DICOM rtst file."""
    structure_name = "GTV-1"
    rtst = RTStructureSet.read(dicom_rtst_path(), reference_image=mock_dicom_image)
    assert tuple(rtst.keys()) == (structure_name,)


def test_dicom_nifti_ibsi_conversion(mock_dicom_image: resmip.Image):
    """Test if the DICOM->nifti conversion is IBSI compliant for RT Structures."""
    structure_name = "GTV-1"
    rtst = RTStructureSet.read(
        dicom_rtst_path(), structure_names=[structure_name], reference_image=mock_dicom_image
    )[structure_name]
    reference_rtst = Segmentation.read(ibsi_rtst_path())
    assert np.all(rtst.numpy() == reference_rtst.numpy())


def test_written_dicom_rtstruct_is_dicom_conformant(
    mock_dicom_segmentation: Segmentation, dicom_validator, tmp_path
):
    """Check that the written DICOM RTSTRUCT follows DICOM standard."""
    output_path = tmp_path / "seg.dcm"
    mock_dicom_segmentation.write(
        output_path, modality=DicomModality.rtstruct.value, reference_image_path=dicom_ct_path()
    )

    result = next(iter(dicom_validator.validate(output_path).values()))

    assert result.errors == 2, result.module_errors
    assert len(result.module_errors["ROI Contour"]) == 1
    assert (
        result.module_errors["ROI Contour"][
            DicomTag(tag=0x30060050, parents=[0x30060039, 0x30060040])
        ].code
        == ErrorCode.InvalidValue
    )
    assert len(result.module_errors["RT ROI Observations"]) == 1
    assert (
        result.module_errors["RT ROI Observations"][
            DicomTag(tag=0x30060085, parents=[0x30060080])
        ].code
        == ErrorCode.TagUnexpected
    )


def test_written_new_dicom_rtstruct_is_dicom_conformant(
    mock_dicom_segmentation: Segmentation, dicom_validator, tmp_path
):
    """Check that the newly written DICOM RTSTRUCT follows DICOM standard."""
    output_path = tmp_path / "seg.dcm"
    new_array = np.zeros_like(mock_dicom_segmentation.numpy(copy=False))
    new_array[1, 2:8, 3:5] = 1
    new_segmentation = Segmentation.from_array(
        new_array,
        spacing=mock_dicom_segmentation.spacing,
        origin=mock_dicom_segmentation.origin,
        direction=mock_dicom_segmentation.direction,
        name=mock_dicom_segmentation.name,
        segmentation_type=mock_dicom_segmentation.segmentation_type,
    )
    new_segmentation.write(
        output_path, modality=DicomModality.rtstruct.value, reference_image_path=dicom_ct_path()
    )

    result = next(iter(dicom_validator.validate(output_path).values()))

    assert result.errors == 2, result.module_errors
    assert len(result.module_errors["ROI Contour"]) == 1
    assert (
        result.module_errors["ROI Contour"][
            DicomTag(tag=0x30060050, parents=[0x30060039, 0x30060040])
        ].code
        == ErrorCode.InvalidValue
    )
    assert len(result.module_errors["RT ROI Observations"]) == 1
    assert (
        result.module_errors["RT ROI Observations"][
            DicomTag(tag=0x30060085, parents=[0x30060080])
        ].code
        == ErrorCode.TagUnexpected
    )


@pytest.mark.parametrize(
    "file_meta_keyword", ["FileMetaInformationGroupLength", "FileMetaInformationVersion"]
)
def test_written_dicom_rtstruct_contains_type_1_file_meta_element(
    file_meta_keyword, mock_dicom_segmentation: Segmentation, tmp_path
):
    """Write the Type 1 File Meta Information elements of PS3.10 Table 7.1-1.

    pydicom adds missing File Meta Information elements only when the file is written with
    ``enforce_file_format=True``; otherwise both are omitted and dciodvfy reports them as
    missing Type 1 attributes. dicom-validator does not report them, so the conformance tests
    above cannot catch their absence.
    """
    output_path = tmp_path / "rtst.dcm"
    mock_dicom_segmentation.write(
        output_path, modality=DicomModality.rtstruct, reference_image_path=dicom_ct_path()
    )

    written_dataset = pydicom.dcmread(output_path)

    assert file_meta_keyword in written_dataset.file_meta


@pytest.fixture(scope="module", params=[None, (0.5, 0.8)], ids=["square", "non_square"])
def pixel_spacing(request) -> tuple[float, float] | None:
    """Row spacing, then column spacing, of the oriented series. ``None`` keeps the source."""
    return request.param


@pytest.fixture(
    scope="module",
    params=[
        pytest.param((dicom_ct_path(), np.eye(3)), id="supine"),
        pytest.param((dicom_ct_path(), PRONE_ROTATION), id="prone"),
        pytest.param((dicom_ct_path(), FEET_FIRST_ROTATION), id="feet_first"),
        pytest.param((dicom_ct_path(), IN_PLANE_ROTATION), id="in_plane_rotation"),
        pytest.param((siemens_mprage_path(), np.eye(3)), id="oblique"),
    ],
)
def oriented_series_path(request, pixel_spacing, tmp_path_factory) -> Path:
    """Copy of a bundled series in one of the orientations RTSTRUCT conversion must support."""
    source_path, rotation = request.param
    return write_rotated_series(
        source_path,
        rotation,
        tmp_path_factory.mktemp("oriented") / "series",
        pixel_spacing=pixel_spacing,
    )


def write_rectangle_rtstruct(series_path: Path, output_path: Path) -> pydicom.Dataset:
    """Write the test rectangle as RTSTRUCT with resmip and return its only contour item."""
    image = resmip.Image.read(series_path)
    segmentation = Segmentation.from_array(
        rectangle_mask(image.size[2], sorted_slice_headers(series_path)[0]),
        spacing=image.spacing,
        origin=image.origin,
        direction=image.direction,
        name="rectangle",
        segmentation_type=resmip.SegmentationType.binary,
    )
    RTStructureSet([segmentation]).write(output_path, reference_image_path=series_path)
    (contour_item,) = pydicom.dcmread(output_path).ROIContourSequence[0].ContourSequence
    return contour_item


def read_displaced_rectangle(
    image: resmip.Image, slice_index: int, displacement: float | np.ndarray, output_path: Path
) -> RTStructureSet:
    """Read the test rectangle from a contour displaced along z from a slice of the test CT.

    The test CT is axial, so z is its slice normal.

    Args:
        image (resmip.Image): Test CT.
        slice_index (int): Slice from which the contour is displaced.
        displacement (float | np.ndarray): Displacement in mm, for all corners or for each one.
        output_path (Path): RTSTRUCT file to write.

    Returns:
        RTStructureSet: Structures read from the file.
    """
    header = sorted_slice_headers(dicom_ct_path())[slice_index]
    contour = patient_from_pixel_coordinates(header, RECTANGLE_CORNERS)
    contour[:, 2] += displacement
    write_contour_rtstruct(contour, "displaced", output_path)
    return RTStructureSet.read(output_path, reference_image=image)


def test_read_places_contour_at_header_position(oriented_series_path: Path, tmp_path):
    """Read a contour into the voxels it encloses, whatever the orientation of the series.

    The corners come from the slice header, not from resmip. A resmip round trip cannot detect
    this error, because a reader and a writer that both ignore the direction cancel out.
    """
    headers = sorted_slice_headers(oriented_series_path)
    contour = patient_from_pixel_coordinates(headers[RECTANGLE_SLICE_INDEX], RECTANGLE_CORNERS)
    rtst_path = write_contour_rtstruct(contour, "rectangle", tmp_path / "rtst.dcm")

    rtst = RTStructureSet.read(rtst_path, reference_image=resmip.Image.read(oriented_series_path))

    np.testing.assert_array_equal(
        rtst["rectangle"].numpy(), rectangle_mask(len(headers), headers[0])
    )


def test_write_places_contour_on_referenced_slice(oriented_series_path: Path, tmp_path):
    """Write a contour that outlines the mask on the plane of the slice it references.

    The contour is projected on the header of the slice named by ``ReferencedSOPInstanceUID``.
    The third coordinate is the distance from that slice, zero only if both match.
    """
    contour_item = write_rectangle_rtstruct(oriented_series_path, tmp_path / "rtst.dcm")
    referenced_uid = contour_item.ContourImageSequence[0].ReferencedSOPInstanceUID
    (referenced_header,) = [
        header
        for header in sorted_slice_headers(oriented_series_path)
        if header.SOPInstanceUID == referenced_uid
    ]

    coordinates = pixel_from_patient_coordinates(
        referenced_header, np.array(contour_item.ContourData, dtype=float).reshape(-1, 3)
    )

    np.testing.assert_allclose(
        [coordinates.min(axis=0), coordinates.max(axis=0)],
        [[*RECTANGLE_CORNERS.min(axis=0), 0], [*RECTANGLE_CORNERS.max(axis=0), 0]],
        atol=1e-3,
    )


def test_write_references_slice_containing_mask(oriented_series_path: Path, tmp_path):
    """Reference the slice of the series that has the same position as the mask slice."""
    expected_header = sorted_slice_headers(oriented_series_path)[RECTANGLE_SLICE_INDEX]

    contour_item = write_rectangle_rtstruct(oriented_series_path, tmp_path / "rtst.dcm")

    referenced_uid = contour_item.ContourImageSequence[0].ReferencedSOPInstanceUID
    assert referenced_uid == expected_header.SOPInstanceUID


def test_read_contour_just_before_first_slice(mock_dicom_image: resmip.Image, tmp_path):
    """Read a contour 0.0001 mm before the first slice centre into the first slice."""
    rtst = read_displaced_rectangle(mock_dicom_image, 0, -0.0001, tmp_path / "rtst.dcm")

    assert rtst["displaced"].numpy()[0].sum() == 30 * 40


def test_read_skips_contour_beyond_last_slice(mock_dicom_image: resmip.Image, tmp_path):
    """Skip a contour 0.6 slices (1.8 mm) past the last slice centre, without an error."""
    rtst = read_displaced_rectangle(mock_dicom_image, -1, 1.8, tmp_path / "rtst.dcm")

    assert rtst["displaced"].numpy().sum() == 0


def test_read_warns_about_contour_beyond_last_slice(
    mock_dicom_image: resmip.Image, tmp_path, caplog
):
    """Name the structure in a warning when one of its contours lies outside the image."""
    with caplog.at_level(logging.WARNING):
        read_displaced_rectangle(mock_dicom_image, -1, 1.8, tmp_path / "rtst.dcm")

    assert "displaced" in caplog.text


def test_read_accepts_contour_with_rounded_coordinates(mock_dicom_image: resmip.Image, tmp_path):
    """Read a contour whose vertices differ by 0.01 mm along the slice normal.

    Coordinates rounded to 0.01 mm differ by this much on an oblique slice.
    """
    rtst = read_displaced_rectangle(
        mock_dicom_image, 5, np.array([0, 0.01, 0, 0.01]), tmp_path / "rtst.dcm"
    )

    assert list(rtst) == ["displaced"]


def test_read_drops_structure_with_tilted_contour(mock_dicom_image: resmip.Image, tmp_path):
    """Drop a structure whose contour spans 0.2 slices (0.6 mm) along the slice normal."""
    rtst = read_displaced_rectangle(
        mock_dicom_image, 5, np.array([0, 0.6, 0.6, 0]), tmp_path / "rtst.dcm"
    )

    assert not list(rtst)


def test_read_assigns_contour_between_slices_to_nearest(mock_dicom_image: resmip.Image, tmp_path):
    """Read a contour 0.3 slices (0.9 mm) past a slice centre into that slice."""
    rtst = read_displaced_rectangle(
        mock_dicom_image, RECTANGLE_SLICE_INDEX, 0.9, tmp_path / "rtst.dcm"
    )

    np.testing.assert_array_equal(
        rtst["displaced"].numpy(), rectangle_mask(60, sorted_slice_headers(dicom_ct_path())[0])
    )


def test_read_warns_about_contour_between_slices(mock_dicom_image: resmip.Image, tmp_path, caplog):
    """Report the structure and the distance when a contour is 0.3 slices off a slice centre."""
    with caplog.at_level(logging.WARNING):
        read_displaced_rectangle(mock_dicom_image, 5, 0.9, tmp_path / "rtst.dcm")

    assert "displaced" in caplog.text and "0.3" in caplog.text


def test_write_raises_when_series_misses_a_slice(tmp_path):
    """Refuse a series with a gap, whose slices cannot match those of a regular mask.

    The mean slice spacing still agrees with the mask, so only the position of each slice
    reveals the gap. Written contours would be up to one slice away from their image.
    """
    series_path = write_rotated_series(dicom_ct_path(), np.eye(3), tmp_path / "series")
    missing_header = sorted_slice_headers(series_path)[20]
    (missing_path,) = [
        slice_path
        for slice_path in series_path.iterdir()
        if pydicom.dcmread(slice_path, stop_before_pixels=True).SOPInstanceUID
        == missing_header.SOPInstanceUID
    ]
    missing_path.unlink()
    slice_positions = sorted_slice_positions(series_path)
    slice_spacing = np.ptp(slice_positions[:, 2]) / (len(slice_positions) - 1)
    segmentation = Segmentation.from_array(
        rectangle_mask(len(slice_positions), missing_header),
        spacing=(*(float(value) for value in missing_header.PixelSpacing), float(slice_spacing)),
        origin=tuple(slice_positions[0].tolist()),
        direction=tuple(np.eye(3).ravel().tolist()),
        name="rectangle",
        segmentation_type=resmip.SegmentationType.binary,
    )

    with pytest.raises(ValueError, match="slice"):
        RTStructureSet([segmentation]).write(
            tmp_path / "rtst.dcm", reference_image_path=series_path
        )
