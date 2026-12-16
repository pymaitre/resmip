"""Test module for series.py."""

# pylint: disable=W0621

import json
from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk

import resmip.dicom_utils.series as dicom_series
from resmip import read_image, write_image
from resmip.dicom_utils.constants import (
    DICOM_FIELDS,
    SERIES_DEPENDENT_FIELDS,
    string_tag_for_keyword,
)
from resmip.image.image import Image

from .utils import (
    FEET_FIRST_ROTATION,
    SAGITTAL_ROTATION,
    dicom_ct_path,
    siemens_mprage_path,
    sorted_slice_positions,
    write_rotated_series,
)


def compare_dicom_pixels(image: Image, dicom_path: Path):
    """Compare dicom pixel values between slices."""
    image_array = image.numpy()
    min_instance_number = np.array(json.loads(image.metadata["slice_indexes"])).max()
    for dicom_file in dicom_path.glob("*.dcm"):
        dataset = pydicom.dcmread(dicom_file)
        if dataset["Modality"].value != "CT":
            continue
        slice_index = min_instance_number - dataset["InstanceNumber"].value
        pixel_array = np.frombuffer(dataset.PixelData, dtype=np.int16).reshape(
            (dataset["Rows"].value, dataset["Columns"].value)
        )
        assert np.all(pixel_array == image_array[slice_index, :, :])


def compare_dicom_images(image: Image, reference_path: Path):
    """Compare dicom pixel values between files."""
    series_id = sitk.ImageSeriesReader().GetGDCMSeriesIDs(str(reference_path))[0]
    dicom_series_files = sitk.ImageSeriesReader().GetGDCMSeriesFileNames(
        str(reference_path), series_id
    )
    dicom_series_reader = sitk.ImageSeriesReader()
    dicom_series_reader.SetFileNames(dicom_series_files)
    dicom_series_reader.MetaDataDictionaryArrayUpdateOn()
    dicom_series_reader.LoadPrivateTagsOn()
    dicom_image = dicom_series_reader.Execute()

    np.testing.assert_equal(sitk.GetArrayFromImage(dicom_image), image.numpy())
    assert dicom_image.GetOrigin() == image.origin
    np.testing.assert_allclose(dicom_image.GetDirection(), image.direction)
    np.testing.assert_allclose(dicom_image.GetSpacing(), image.spacing)


def test_dicom_image_pixel_array():
    """Check if the pixel grid read by SimpleITK corresponds to the one in the Dicom files."""
    image, image_metadata = dicom_series.read(dicom_ct_path())
    image_array = sitk.GetArrayFromImage(image) + 1000
    new_image = Image(sitk.GetImageFromArray(image_array))
    new_image.metadata = image_metadata
    compare_dicom_pixels(new_image, dicom_ct_path())


def test_saved_dicom_series_pixels(mock_dicom_image: Image, tmp_path):
    """Check if the saved Dicom series pixel grid is saved correctly."""
    mock_dicom_image.write(tmp_path)
    compare_dicom_images(mock_dicom_image, tmp_path)


def test_saved_dicom_series_pixels_different_direction(mock_dicom_image: Image, tmp_path):
    """Check if the saved Dicom series pixel grid is saved correctly."""
    np.random.seed(0)
    x_dir = np.random.random(3)
    x_dir /= np.linalg.norm(x_dir)
    y_dir = np.random.random(3)
    y_dir -= y_dir @ x_dir * x_dir
    y_dir /= np.linalg.norm(y_dir)
    z_dir = np.cross(x_dir, y_dir)
    mock_dicom_image.direction = (*x_dir, *y_dir, *z_dir)
    mock_dicom_image.write(tmp_path)

    compare_dicom_images(mock_dicom_image, tmp_path)


def test_saved_dicom_series_patient_data(mock_dicom_image: Image, tmp_path):
    """Check if dicom header values are the same."""
    mock_dicom_image.write(tmp_path)

    for dicom_file in tmp_path.glob("*.dcm"):
        dataset = pydicom.dcmread(dicom_file)
        for name in DICOM_FIELDS:
            tag = string_tag_for_keyword(name)
            if name in SERIES_DEPENDENT_FIELDS:
                continue
            if tag in mock_dicom_image.metadata:
                if dataset[name].VR == "DS":  # DecimalString
                    # Empty field in the header
                    if mock_dicom_image.metadata[tag] == "":
                        assert dataset[name].value is None
                        continue
                    try:
                        assert float(dataset[name].value) == float(mock_dicom_image.metadata[tag])
                    except TypeError:  # list[float]
                        elements = mock_dicom_image.metadata[tag].split("\\")
                        for i, element in enumerate(dataset[name].value):
                            assert float(element) == float(elements[i])
                else:
                    if "\\" in mock_dicom_image.metadata[tag]:
                        assert set(dataset[name].value) == set(
                            mock_dicom_image.metadata[tag].split("\\")
                        )
                    else:
                        if isinstance(dataset[name].value, str):
                            assert (
                                dataset[name].value.strip()
                                == mock_dicom_image.metadata[tag].strip()
                            )
                        elif dataset[name].value is None:
                            assert mock_dicom_image.metadata[tag] in [None, ""]
                        else:
                            assert dataset[name].value == mock_dicom_image.metadata[tag]


def test_read_image_from_main(mock_dicom_image: Image):
    """Check if the read_image function behaves as expected."""
    input_image_main = read_image(dicom_ct_path())
    assert input_image_main == mock_dicom_image


def test_write_image_from_main(mock_dicom_image: Image, tmp_path):
    """Check if the write_image function behaves as expected."""
    mock_dicom_image.write(tmp_path / "from_class")
    write_image(mock_dicom_image, tmp_path / "from_main")

    image_from_class = Image.read(tmp_path / "from_class")
    image_from_main = Image.read(tmp_path / "from_main")

    assert image_from_class == image_from_main


def test_multiple_modalities_in_same_folder():
    """Read dicom CT image with other modalities in the same directory."""
    multiple_modalities_path = Path(__file__).parent / "Dicom" / "dicompyler_img"
    input_image_files = dicom_series.get_series_dicom_files(multiple_modalities_path)
    assert input_image_files == (multiple_modalities_path / "ct.0.dcm",)


def test_read_series_in_empty_folder(tmp_path):
    """Read dicom CT image in an empty directory."""
    input_image_files = dicom_series.get_series_dicom_files(tmp_path)
    assert input_image_files == tuple()


def test_spacing_single_slice_series(caplog):
    """Test voxel spacing for series with only one z slice."""
    image_path = Path(__file__).parent / "Dicom" / "dicompyler_img"
    image = Image.read(image_path)
    sitk_image = sitk.ReadImage(str(image_path / "ct.0.dcm"))
    assert image.metadata[string_tag_for_keyword("Modality")] == "CT"
    assert sitk_image.GetSpacing() == image.spacing
    for record in caplog.records:
        assert record.levelname == "WARNING"
    assert "Only 1 slice detected. Setting z voxel spacing to 1 mm." in caplog.text


def test_read_spacing_matches_simpleitk_for_non_square_pixels(non_square_pixel_ct_path: Path):
    """Read a non-square-pixel series with the same (x, y, z) spacing as SimpleITK.

    PixelSpacing stores the row spacing (y) before the column spacing (x). The through-plane
    spacing is derived from slice positions rather than stored, hence the tolerance.
    """
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(non_square_pixel_ct_path)))
    expected_spacing_xyz = reader.Execute().GetSpacing()

    image = Image.read(non_square_pixel_ct_path)

    np.testing.assert_allclose(image.spacing, expected_spacing_xyz, atol=1e-6)


def test_read_places_last_oblique_slice_at_header_position():
    """The last slice of an oblique series lies at its ``ImagePositionPatient``.

    Its normal is oblique to patient z, so a spacing measured along z is too short and the
    error grows with the slice index.
    """
    expected_position = sorted_slice_positions(siemens_mprage_path())[-1]

    image = Image.read(siemens_mprage_path())

    last_slice_position = image.TransformIndexToPhysicalPoint((0, 0, image.size[2] - 1))
    assert last_slice_position == pytest.approx(expected_position, abs=1e-3)


@pytest.mark.parametrize(
    "rotation",
    [
        pytest.param(SAGITTAL_ROTATION, id="sagittal"),
        pytest.param(FEET_FIRST_ROTATION, id="feet_first"),
    ],
)
def test_read_places_last_rotated_slice_at_header_position(rotation, tmp_path: Path):
    """The last slice lies at its ``ImagePositionPatient`` whatever the slice normal.

    Patient z is constant across sagittal slices, and decreases along the normal of a
    feet-first series.
    """
    series_path = write_rotated_series(dicom_ct_path(), rotation, tmp_path / "rotated_ct")
    expected_position = sorted_slice_positions(series_path)[-1]

    image = Image.read(series_path)

    last_slice_position = image.TransformIndexToPhysicalPoint((0, 0, image.size[2] - 1))
    assert last_slice_position == pytest.approx(expected_position, abs=1e-3)


def test_write_preserves_pixel_spacing_of_non_square_pixel_series(
    non_square_pixel_ct_path: Path, tmp_path: Path
):
    """Write every slice of a read non-square-pixel series with the source PixelSpacing.

    The source slices hold PixelSpacing [0.5, 0.8], row spacing first.
    """
    output_path = tmp_path / "written_ct"
    image = Image.read(non_square_pixel_ct_path)

    image.write(output_path)

    written_pixel_spacings = [
        [float(value) for value in pydicom.dcmread(slice_path).PixelSpacing]
        for slice_path in sorted(output_path.glob("*.dcm"))
    ]
    np.testing.assert_allclose(written_pixel_spacings, [[0.5, 0.8]] * image.size[2], atol=1e-6)


@pytest.mark.parametrize("existing_ids", [True, False])
def test_series_ids(existing_ids, mock_dicom_image: Image, tmp_path: Path):
    """Test if saved DICOM series have correct series/study ids."""
    patient_id = mock_dicom_image.patient_id
    assert patient_id != ""
    study_instance_uid = mock_dicom_image.study_instance_uid
    assert study_instance_uid != ""
    series_instance_uid = mock_dicom_image.series_instance_uid
    assert series_instance_uid != ""
    mock_dicom_image.write(filename=tmp_path, use_existing_ids=existing_ids)
    dicom_files = list(tmp_path.glob("*.dcm"))
    assert len(dicom_files) == mock_dicom_image.size[2]
    for dicom_slice in dicom_files:
        ds = pydicom.dcmread(dicom_slice)
        assert ds["PatientID"].value == patient_id
        assert ds["StudyInstanceUID"].value == study_instance_uid
        if existing_ids:
            assert ds["SeriesInstanceUID"].value == series_instance_uid
        else:
            assert ds["SeriesInstanceUID"].value != series_instance_uid


@pytest.mark.parametrize("existing_ids", [True, False])
def test_series_ids_empty_image(existing_ids, mock_dicom_image: Image, tmp_path: Path):
    """Test if saved DICOM series have correct series/study ids."""
    empty_image = Image.from_array(
        mock_dicom_image.numpy(),
        spacing=mock_dicom_image.spacing,
        origin=mock_dicom_image.origin,
        direction=mock_dicom_image.direction,
    )
    patient_id = empty_image.patient_id
    assert patient_id == ""
    study_instance_uid = empty_image.study_instance_uid
    assert study_instance_uid == ""
    series_instance_uid = empty_image.series_instance_uid
    assert series_instance_uid == ""
    empty_image.write(filename=tmp_path, use_existing_ids=existing_ids)
    dicom_files = list(tmp_path.glob("*.dcm"))
    assert len(dicom_files) == empty_image.size[2]
    for dicom_slice in dicom_files:
        ds = pydicom.dcmread(dicom_slice)
        assert ds["PatientID"].value == patient_id
        assert ds["StudyInstanceUID"].value != study_instance_uid
        assert ds["SeriesInstanceUID"].value != series_instance_uid
