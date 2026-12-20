"""Read and write dicom RT Structure Sets."""

import logging
import re
from dataclasses import dataclass
from functools import partial
from multiprocessing.pool import ThreadPool
from pathlib import Path

import matplotlib
import pydicom
import SimpleITK as sitk
from pydicom.dataset import Dataset

from resmip.segmentation.dicom.rt_utils_wrapper import RTStruct
from resmip.segmentation.dicom.rtstruct import _convert_single_structure
from resmip.utils import PathLike

logger = logging.getLogger(__name__)


@dataclass
class DicomStructure:
    """Structure read by the platipy wrapper."""

    name: str
    """Name of the structure."""
    image: sitk.Image
    """Structure mask as SimpleITK Image."""


def convert_single_structure(
    reference_image: sitk.Image,
    struct_point_sequence: dict[str, Dataset],
    struct_ds: Dataset,
) -> DicomStructure:
    """Convert a DICOM RT Structure to NIFTI.

    The reader of ``Segmentation`` does the conversion. This function keeps the name format of
    ``RTStructure``: it replaces each sequence of whitespace with ``_``.

    Args:
        reference_image (sitk.Image): 3D image associated with the structure.
        struct_point_sequence (dict[str, Dataset]): dictionary containing the
            sequence of points of the RT Structure.

                - key: string representing ROI Number
                - value: Dataset containing RT Structure data (including slice polygons)
        struct_ds (Dataset): single element of the Structure Set ROI Sequence
            containing ROI information, including ROI Number and ROI Name.

    Returns:
        DicomStructure: object containing structure name and structure image.
        If the contour is not valid, return an empy DicomStructure(None, None)
    """
    annotation = _convert_single_structure(reference_image, struct_point_sequence, struct_ds)
    if annotation.name is None:
        return DicomStructure(None, None)
    return DicomStructure("_".join(struct_ds.ROIName.split()), annotation.image)


def read(  # pylint: disable=too-many-locals
    rtst_path: Path,
    reference_image: sitk.Image,
    structure_names: str | list[str] | None = None,
    parallel: bool = False,
    regex: bool = False,
) -> list[DicomStructure]:
    """Read DICOM ST Structure Set file and convert it into a list of RTStructure (nifti) objects.

    Args:
        rtst_path (Path): full path of the RT Structure Set.
        reference_image (sitk.Image): 3D image associated with the structure set.
        structure_names (str | list[str] | None): structure name or list
            of structure names to convert. Other structures will not be converted.
            If set to None, all structures found will be converted.
        parallel (bool): read RT Structures in parallel.
        regex (bool): if set to true, structure names are searched as regular expression pattern,
            otherwise only exact matches are returned.

    Returns:
        list[DicomStructure]: list of matching RTStructure (nifti) objects.
    """
    dicom_struct = pydicom.dcmread(rtst_path, force=True)

    struct_point_sequence = {cs.ReferencedROINumber: cs for cs in dicom_struct.ROIContourSequence}
    structure_sets = []
    dicom_structures = list(dicom_struct["StructureSetROISequence"].value)

    if isinstance(structure_names, str):
        structure_names = [structure_names]

    if structure_names is not None:
        matched_dicom_structures = []
        for dicom_structure in dicom_structures:
            if regex is True:
                for structure_name in structure_names:
                    if re.search(structure_name.lower(), dicom_structure["ROIName"].value.lower()):
                        matched_dicom_structures.append(dicom_structure)
                        break
            else:
                if dicom_structure["ROIName"].value in structure_names:
                    matched_dicom_structures.append(dicom_structure)
    else:
        matched_dicom_structures = dicom_structures
    if len(matched_dicom_structures) == 0:
        logger.warning("No matching structures found.")
    if parallel is True:
        num_threads = max(len(matched_dicom_structures), 1)
        with ThreadPool(num_threads) as p:
            structure_sets = p.map(
                partial(convert_single_structure, reference_image, struct_point_sequence),
                matched_dicom_structures,
            )
    else:
        for matched_dicom_structure in matched_dicom_structures:
            nifti_structure = convert_single_structure(
                reference_image, struct_point_sequence, matched_dicom_structure
            )
            structure_sets.append(nifti_structure)
    return structure_sets


def write(
    rt_structures: dict[str, sitk.Image],
    save_path: PathLike,
    dcm_series_path: PathLike,
    color_map: matplotlib.colors.Colormap = matplotlib.colormaps.get_cmap("rainbow"),
    series_description: str = "",
) -> None:
    """Write RT Structures to dicom file.

    Wrapper of convert_nifti from platipy.dicom.io.nifti_to_rtstruct.

    Args:
        rt_structures (dict[str, sitk.Image]): collection of structure name and structure mask.
        save_path (PathLike): full path of the generated dicom file.
        dcm_series_path (PathLike): path of the directory containing the reference dicom image.
        color_map (matplotlib.colors.Colormap): Colormap to use for output. Defaults to
            matplotlib.colormaps.get_cmap("rainbow").
        series_description (str): Series Description for the saved DICOM
            RT Structure Set.
    """
    logger.info("Will convert the following masks to RTStruct:")
    save_path = Path(save_path)
    if dcm_series_path is None:
        raise ValueError("The path of the reference dicom series must be specified.")
    dcm_series_path = Path(dcm_series_path)

    rtstruct = RTStruct.create_new(
        dicom_series_path=str(dcm_series_path), series_description=series_description
    )

    for mask_name in rt_structures:
        # Use a hash of the name to get the color from the supplied color map
        color = color_map(hash(mask_name) % 256)
        color = color[:3]
        color = [int(c * 255) for c in color]

        mask = rt_structures[mask_name]
        if not isinstance(mask, sitk.Image):
            mask = sitk.ReadImage(str(mask))

        rtstruct.add_roi(
            mask=mask,
            color=color,
            name=mask_name,
        )

    rtstruct.save(save_path)
