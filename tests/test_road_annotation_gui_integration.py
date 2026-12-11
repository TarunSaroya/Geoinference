from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image

from src.evaluation import road_annotation_dialogs as dialogs
from src.evaluation import road_annotation_gui as gui
from src.evaluation.road_annotation_dialogs import (
    AnnotationDialog,
    validate_driving_side_assessment,
    validate_image_assessment,
)
from src.evaluation.road_annotation_gui import (
    RoadAnnotationGUI,
    load_annotation_image,
)
from src.evaluation.road_annotation_viewport import (
    RoadDrawingState,
)
from src.utils.image_loader import ImageLoader
from tests.test_road_annotation_gui import (
    session as session,
)


@pytest.fixture
def editor(session):
    instance = RoadAnnotationGUI.__new__(RoadAnnotationGUI)

    instance.root = Mock()
    instance.session = session
    instance.canvas = Mock()
    instance.drawing = RoadDrawingState()

    instance.image = Image.new(
        "RGB",
        (100, 80),
    )

    instance.photo = None
    instance.viewport = None
    instance.loaded_path = None
    instance.rendered_size = None
    instance.selected_annotation = None

    return instance


@pytest.fixture
def assessment():
    return {
        "road_visibility": "visible",
        "marking_visibility": "uncertain",
        "image_notes": "Markings obscured by shadow.",
        "limitations": ("shadow", "distance"),
    }


@pytest.fixture
def color_image(tmp_path):
    path = tmp_path / "colors.png"

    pixels = np.zeros(
        (40, 60, 3),
        dtype=np.uint8,
    )

    pixels[:, :20] = (255, 0, 0)
    pixels[:, 20:40] = (0, 255, 0)
    pixels[:, 40:] = (0, 0, 255)

    Image.fromarray(pixels).save(path)

    return path


def test_shared_loader_returns_pillow_image(color_image):
    image = load_annotation_image(color_image)

    assert isinstance(image, Image.Image)
    assert image.mode == "RGB"
    assert image.size == (60, 40)


def test_shared_loader_preserves_rgb_colors(color_image):
    image = load_annotation_image(color_image)

    assert image.getpixel((10, 10)) == (255, 0, 0)
    assert image.getpixel((30, 10)) == (0, 255, 0)
    assert image.getpixel((50, 10)) == (0, 0, 255)


def test_shared_loader_matches_inference_pixels(
    color_image,
):
    inference = ImageLoader.load(str(color_image))

    expected = cv2.cvtColor(
        inference.image,
        cv2.COLOR_BGR2RGB,
    )

    actual = np.asarray(load_annotation_image(color_image))

    np.testing.assert_array_equal(
        actual,
        expected,
    )


def test_shared_loader_uses_inference_loader(
    monkeypatch,
    color_image,
):
    original_loader = ImageLoader.load

    spy = Mock(
        wraps=original_loader,
    )

    monkeypatch.setattr(
        ImageLoader,
        "load",
        spy,
    )

    load_annotation_image(color_image)

    spy.assert_called_once_with(str(color_image))


@pytest.mark.parametrize(
    "orientation",
    [1, 3, 6, 8],
)
def test_shared_loader_matches_exif_orientation(
    tmp_path,
    orientation,
):
    path = tmp_path / f"orientation_{orientation}.jpg"

    pixels = np.zeros(
        (30, 60, 3),
        dtype=np.uint8,
    )

    pixels[:15, :30] = (255, 0, 0)
    pixels[:15, 30:] = (0, 255, 0)
    pixels[15:, :30] = (0, 0, 255)
    pixels[15:, 30:] = (255, 255, 0)

    source = Image.fromarray(pixels)

    exif = source.getexif()
    exif[274] = orientation

    source.save(
        path,
        exif=exif,
        quality=100,
        subsampling=0,
    )

    inference = ImageLoader.load(str(path))

    expected = cv2.cvtColor(
        inference.image,
        cv2.COLOR_BGR2RGB,
    )

    actual = load_annotation_image(path)

    assert actual.size == (
        inference.width,
        inference.height,
    )

    np.testing.assert_array_equal(
        np.asarray(actual),
        expected,
    )


def test_shared_loader_handles_grayscale(tmp_path):
    path = tmp_path / "grayscale.png"

    Image.new(
        "L",
        (20, 30),
        127,
    ).save(path)

    image = load_annotation_image(path)

    assert image.mode == "RGB"
    assert image.size == (20, 30)
    assert image.getpixel((5, 5)) == (127, 127, 127)


def test_shared_loader_handles_rgba(tmp_path):
    path = tmp_path / "rgba.png"

    Image.new(
        "RGBA",
        (20, 30),
        (100, 150, 200, 128),
    ).save(path)

    image = load_annotation_image(path)

    assert image.mode == "RGB"
    assert image.size == (20, 30)

    assert image.getpixel((5, 5)) == (
        100,
        150,
        200,
    )


def test_shared_loader_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_annotation_image(tmp_path / "missing.jpg")


def test_shared_loader_rejects_corrupt_file(tmp_path):
    path = tmp_path / "corrupt.jpg"

    path.write_bytes(b"not a valid image")

    with pytest.raises(FileNotFoundError):
        load_annotation_image(path)


def test_shared_loader_wraps_opencv_error(
    monkeypatch,
    color_image,
):
    monkeypatch.setattr(
        ImageLoader,
        "load",
        Mock(side_effect=cv2.error("Decode failed")),
    )

    with pytest.raises(
        ValueError,
        match="Unable to decode",
    ):
        load_annotation_image(color_image)


def test_gui_loads_current_image(
    editor,
    monkeypatch,
):
    expected = Image.new(
        "RGB",
        (80, 60),
    )

    loader = Mock(
        return_value=expected,
    )

    monkeypatch.setattr(
        gui,
        "load_annotation_image",
        loader,
    )

    editor._load_image()

    loader.assert_called_once_with(editor.session.current_record.image_path)

    assert editor.image is expected

    assert editor.loaded_path == (editor.session.current_record.image_path)


def test_gui_reuses_cached_image(
    editor,
    monkeypatch,
):
    editor.loaded_path = editor.session.current_record.image_path

    original = editor.image

    loader = Mock()

    monkeypatch.setattr(
        gui,
        "load_annotation_image",
        loader,
    )

    editor._load_image()

    loader.assert_not_called()

    assert editor.image is original


def test_gui_navigation_invalidates_image_cache(
    editor,
    monkeypatch,
):
    editor.loaded_path = editor.session.current_record.image_path

    editor.photo = object()
    editor.viewport = object()
    editor.rendered_size = (100, 80)

    editor.session.next_image()

    expected = Image.new(
        "RGB",
        (50, 40),
    )

    loader = Mock(
        return_value=expected,
    )

    monkeypatch.setattr(
        gui,
        "load_annotation_image",
        loader,
    )

    editor._load_image()

    assert editor.image is expected
    assert editor.photo is None
    assert editor.viewport is None
    assert editor.rendered_size is None

    loader.assert_called_once_with(editor.session.current_record.image_path)


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("Missing image"),
        ValueError("Invalid image"),
        OSError("Unreadable image"),
    ],
)
def test_gui_decode_failure_clears_stale_state(
    editor,
    monkeypatch,
    error,
):
    editor.loaded_path = editor.session.current_record.image_path

    editor.photo = object()
    editor.viewport = object()
    editor.rendered_size = (100, 80)

    editor.session.next_image()

    monkeypatch.setattr(
        gui,
        "load_annotation_image",
        Mock(side_effect=error),
    )

    editor._load_image()

    assert editor.image is None
    assert editor.photo is None
    assert editor.viewport is None
    assert editor.loaded_path is None
    assert editor.rendered_size is None

    editor.canvas.delete.assert_called_once_with("all")

    editor.canvas.create_text.assert_called_once()


def test_gui_recovers_after_decode_failure(
    editor,
    monkeypatch,
):
    expected = Image.new(
        "RGB",
        (60, 40),
    )

    loader = Mock(
        side_effect=[
            FileNotFoundError("Missing image"),
            expected,
        ],
    )

    monkeypatch.setattr(
        gui,
        "load_annotation_image",
        loader,
    )

    editor._load_image()

    assert editor.image is None

    editor._load_image()

    assert editor.image is expected
    assert loader.call_count == 2


def test_gui_assessment_is_atomic(
    editor,
    monkeypatch,
    assessment,
):
    original = editor.session.dataset

    monkeypatch.setattr(
        gui,
        "visibility_dialog",
        Mock(return_value=assessment),
    )

    editor.edit_visibility()

    record = editor.session.current_record

    for name, value in assessment.items():
        assert getattr(record, name) == value

    editor.session.undo()

    assert editor.session.dataset == original
    assert not editor.session.can_undo


def test_gui_assessment_redo_restores_all_fields(
    editor,
    monkeypatch,
    assessment,
):
    monkeypatch.setattr(
        gui,
        "visibility_dialog",
        Mock(return_value=assessment),
    )

    editor.edit_visibility()

    updated = editor.session.dataset

    editor.session.undo()
    editor.session.redo()

    assert editor.session.dataset == updated


def test_gui_cancelled_assessment_is_unchanged(
    editor,
    monkeypatch,
):
    original = editor.session.dataset

    monkeypatch.setattr(
        gui,
        "visibility_dialog",
        Mock(return_value=None),
    )

    editor.edit_visibility()

    assert editor.session.dataset == original
    assert not editor.session.can_undo
    assert not editor.session.is_dirty


def test_gui_invalid_assessment_is_unchanged(
    editor,
    monkeypatch,
    assessment,
):
    original = editor.session.dataset

    assessment["limitations"] = ("invalid",)

    monkeypatch.setattr(
        gui,
        "visibility_dialog",
        Mock(return_value=assessment),
    )

    with pytest.raises(ValueError):
        editor.edit_visibility()

    assert editor.session.dataset == original
    assert not editor.session.can_undo
    assert not editor.session.is_dirty


def test_gui_assessment_blocked_during_draft(
    editor,
    monkeypatch,
):
    editor.drawing.start_polygon()

    dialog = Mock()

    monkeypatch.setattr(
        gui,
        "visibility_dialog",
        dialog,
    )

    with pytest.raises(ValueError):
        editor.edit_visibility()

    dialog.assert_not_called()


@pytest.mark.parametrize(
    ("method", "dialog_name"),
    [
        ("edit_visibility", "visibility_dialog"),
        ("edit_driving_side", "driving_side_dialog"),
        ("edit_annotation", "region_dialog"),
    ],
)
def test_gui_editing_requires_decoded_image(
    editor,
    monkeypatch,
    method,
    dialog_name,
):
    editor.image = None

    dialog = Mock()

    monkeypatch.setattr(
        gui,
        dialog_name,
        dialog,
    )

    with pytest.raises(
        ValueError,
        match="No decoded image",
    ):
        getattr(editor, method)()

    dialog.assert_not_called()


def test_gui_noop_assessment_preserves_verified_status(
    editor,
    monkeypatch,
):
    editor.session.set_image_assessment(
        road_visibility="absent",
        marking_visibility="absent",
        image_notes="No road in the scene.",
        limitations=(),
    )

    editor.session.set_driving_side("indeterminate")

    editor.session.verify_current()
    editor.session.mark_saved()

    record = editor.session.current_record

    attributes = {
        "road_visibility": record.road_visibility,
        "marking_visibility": record.marking_visibility,
        "image_notes": record.image_notes,
        "limitations": record.limitations,
    }

    monkeypatch.setattr(
        gui,
        "visibility_dialog",
        Mock(return_value=attributes),
    )

    editor.edit_visibility()

    assert editor.session.current_record == record
    assert editor.session.current_record.is_verified
    assert not editor.session.is_dirty


def test_dialog_assessment_validation_is_non_mutating(
    session,
    assessment,
):
    original = session.dataset

    result = validate_image_assessment(
        session.current_record,
        assessment,
    )

    assert result.road_visibility == "visible"
    assert result.annotation_status == "review_required"

    assert session.dataset == original
    assert not session.can_undo


def test_dialog_assessment_rejects_invalid_visibility(
    session,
    assessment,
):
    assessment["road_visibility"] = "invalid"

    with pytest.raises(ValueError):
        validate_image_assessment(
            session.current_record,
            assessment,
        )


def test_dialog_noop_assessment_preserves_pending_status(
    session,
):
    record = session.current_record

    result = validate_image_assessment(
        record,
        {
            "road_visibility": "unknown",
            "marking_visibility": "unknown",
            "image_notes": "",
            "limitations": (),
        },
    )

    assert result is record
    assert result.annotation_status == "pending"


@pytest.mark.parametrize(
    "side",
    ["left", "right"],
)
def test_dialog_driving_side_requires_notes(
    session,
    side,
):
    session.set_road_visibility("visible")

    with pytest.raises(ValueError):
        validate_driving_side_assessment(
            session.current_record,
            {
                "side": side,
                "notes": "",
            },
        )


def test_dialog_driving_side_rejects_absent_road(
    session,
):
    session.set_visibility(
        "absent",
        "absent",
    )

    with pytest.raises(ValueError):
        validate_driving_side_assessment(
            session.current_record,
            {
                "side": "right",
                "notes": "Visible traffic direction.",
            },
        )


def test_dialog_driving_side_validation_is_non_mutating(
    session,
):
    session.set_road_visibility("visible")

    original = session.dataset

    result = validate_driving_side_assessment(
        session.current_record,
        {
            "side": "right",
            "notes": "Visible traffic direction.",
        },
    )

    assert result.driving_side.side == "right"
    assert session.dataset == original


def test_driving_side_dialog_hides_limitations(
    session,
    monkeypatch,
):
    expected = {
        "side": "indeterminate",
        "notes": "",
    }

    factory = Mock(return_value=Mock(result=expected))

    monkeypatch.setattr(
        dialogs,
        "AnnotationDialog",
        factory,
    )

    result = dialogs.driving_side_dialog(
        Mock(),
        session.current_record,
    )

    assert result == expected

    assert factory.call_args.kwargs["show_limitations"] is False


def test_visibility_dialog_configures_validator(
    session,
    monkeypatch,
    assessment,
):
    factory = Mock(return_value=Mock(result=assessment))

    monkeypatch.setattr(
        dialogs,
        "AnnotationDialog",
        factory,
    )

    result = dialogs.visibility_dialog(
        Mock(),
        session.current_record,
    )

    assert result == assessment

    validator = factory.call_args.kwargs["validator"]

    validator(assessment)

    invalid = {
        **assessment,
        "road_visibility": "invalid",
    }

    with pytest.raises(ValueError):
        validator(invalid)


@pytest.fixture
def dialog_instance():
    instance = AnnotationDialog.__new__(AnnotationDialog)

    instance.variables = {
        "road_visibility": Mock(get=Mock(return_value="visible")),
    }

    instance.note_widgets = {
        "image_notes": Mock(get=Mock(return_value="  Original notes  ")),
    }

    instance.initial_limitations = (
        "shadow",
        "blur",
    )

    instance.limitation_variables = {
        "blur": Mock(get=Mock(return_value=True)),
        "shadow": Mock(get=Mock(return_value=True)),
        "distance": Mock(get=Mock(return_value=False)),
    }

    instance.show_limitations = True
    instance.validator = None
    instance.error_variable = Mock()
    instance._validated_result = None
    instance.result = None

    return instance


def test_dialog_preserves_note_whitespace(
    dialog_instance,
):
    assert dialog_instance.validate()

    dialog_instance.apply()

    assert dialog_instance.result["image_notes"] == "  Original notes  "


def test_dialog_preserves_limitation_order(
    dialog_instance,
):
    assert dialog_instance.validate()

    dialog_instance.apply()

    assert dialog_instance.result["limitations"] == (
        "shadow",
        "blur",
    )


def test_dialog_appends_new_limitations(
    dialog_instance,
):
    dialog_instance.limitation_variables["distance"].get.return_value = True

    assert dialog_instance.validate()

    dialog_instance.apply()

    assert dialog_instance.result["limitations"] == (
        "shadow",
        "blur",
        "distance",
    )


def test_dialog_removes_unselected_limitations(
    dialog_instance,
):
    dialog_instance.limitation_variables["shadow"].get.return_value = False

    assert dialog_instance.validate()

    dialog_instance.apply()

    assert dialog_instance.result["limitations"] == ("blur",)


def test_dialog_omits_hidden_limitations(
    dialog_instance,
):
    dialog_instance.show_limitations = False

    assert dialog_instance.validate()

    dialog_instance.apply()

    assert "limitations" not in dialog_instance.result


def test_dialog_validation_failure_clears_stale_result(
    dialog_instance,
):
    assert dialog_instance.validate()

    dialog_instance.validator = Mock(side_effect=ValueError("Invalid assessment"))

    assert not dialog_instance.validate()

    assert dialog_instance._validated_result is None

    dialog_instance.error_variable.set.assert_called_with("Invalid assessment")
