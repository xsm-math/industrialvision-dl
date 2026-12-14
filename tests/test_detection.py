from pathlib import Path

import pytest

from industrialvision.det_dataset import Box, pair_names, read_voc, read_yolo_boxes
from industrialvision.detection import unmatched


@pytest.fixture
def annotation(tmp_path: Path) -> Path:
    path = tmp_path / "crazing_1.xml"
    path.write_text(
        """<annotation>
<filename>crazing_1</filename><size><width>200</width><height>200</height></size>
<object><name>rolled-in_scale</name><difficult>1</difficult><truncated>1</truncated>
<bndbox><xmin>1</xmin><ymin>2</ymin><xmax>200</xmax><ymax>200</ymax></bndbox>
</object></annotation>""",
        encoding="utf-8",
    )
    return path


def test_voc_uses_box_class_and_preserves_inclusive_edges(
    annotation: Path, tmp_path: Path
) -> None:
    boxes, short = read_voc(annotation, "crazing_1.jpg", (200, 200))
    assert short
    assert boxes == [Box(4, (0, 1, 200, 200), difficult=True, truncated=True)]
    label = tmp_path / "crazing_1.txt"
    label.write_text(boxes[0].yolo((200, 200)), encoding="ascii")
    normalized = read_yolo_boxes(label, (200, 200))
    assert normalized[0].xyxy == pytest.approx((0, 1, 200, 200))
    assert pair_names("rolled-in_scale_145") == ("rolled_in_scale", "RS_145.bmp")


def test_voc_rejects_wrong_image_and_invalid_coordinates(annotation: Path) -> None:
    with pytest.raises(ValueError, match="does not name"):
        read_voc(annotation, "crazing_20.jpg", (200, 200))
    annotation.write_text(annotation.read_text().replace("<xmax>200", "<xmax>201"))
    with pytest.raises(ValueError, match="bounds"):
        read_voc(annotation, "crazing_1.jpg", (200, 200))


def test_case_matching_is_class_aware_and_one_to_one() -> None:
    first = Box(0, (0, 0, 10, 10))
    second = Box(1, (15, 15, 25, 25))
    false_positive, missed = unmatched(
        [first, second], [(first, 0.95), (first, 0.8), (Box(2, second.xyxy), 0.9)]
    )
    assert false_positive == {1, 2}
    assert missed == {1}
