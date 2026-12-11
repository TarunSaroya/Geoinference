import tkinter as tk
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from src.evaluation.road_annotation import (
    ImageRoadAnnotation,
    RoadAnnotationPoint,
    RoadAnnotationPolygon,
    RoadAnnotationPolyline,
)
from src.evaluation.road_annotation_dialogs import (
    driving_side_dialog,
    marking_dialog,
    region_dialog,
    visibility_dialog,
)
from src.evaluation.road_annotation_session import (
    RoadAnnotationSession,
)
from src.evaluation.road_annotation_viewport import (
    CanvasPoint,
    ImageViewport,
    RoadDrawingState,
)
from src.utils.image_loader import ImageLoader

ROAD_COLOR = "#22c55e"
MARKING_COLOR = "#38bdf8"
SELECTED_COLOR = "#ffffff"
DRAFT_COLOR = "#f59e0b"


def load_annotation_image(path: Path) -> Image.Image:
    """Decode an annotation image using the inference image loader."""

    try:
        image_data = ImageLoader.load(str(path))

        rgb_image = cv2.cvtColor(
            image_data.image,
            cv2.COLOR_BGR2RGB,
        )

    except cv2.error as error:
        raise ValueError("Unable to decode or convert annotation image") from error

    return Image.fromarray(rgb_image)


def canvas_coordinates(
    points: tuple[RoadAnnotationPoint, ...],
    viewport: ImageViewport,
) -> tuple[float, ...]:
    coordinates = []

    for point in points:
        canvas_point = viewport.normalized_to_canvas(point)

        coordinates.extend(
            (
                canvas_point.x,
                canvas_point.y,
            )
        )

    return tuple(coordinates)


def preview_polygon(
    drawing: RoadDrawingState,
) -> RoadAnnotationPolygon:
    if drawing.mode != "polygon":
        raise ValueError("No active polygon drawing")

    return RoadAnnotationPolygon(
        points=drawing.points,
    )


def preview_marking(
    drawing: RoadDrawingState,
) -> tuple[RoadAnnotationPolyline, ...]:
    if drawing.mode != "polyline":
        raise ValueError("No active marking drawing")

    segments = drawing.segments

    if drawing.points:
        segment = RoadAnnotationPolyline(
            points=drawing.points,
        )

        if segment in segments:
            raise ValueError("Duplicate marking segment")

        segments = (*segments, segment)

    if not segments:
        raise ValueError("Marking requires at least one segment")

    return segments


def commit_region(
    session: RoadAnnotationSession,
    drawing: RoadDrawingState,
    attributes: dict,
):
    polygon = preview_polygon(drawing)

    region = session.add_road_region(
        points=polygon.points,
        **attributes,
    )

    drawing.cancel()

    return region


def commit_marking(
    session: RoadAnnotationSession,
    drawing: RoadDrawingState,
    attributes: dict,
):
    segments = preview_marking(drawing)

    marking = session.add_road_marking(
        polylines=segments,
        **attributes,
    )

    drawing.cancel()

    return marking


def validate_visibility_edit(
    record: ImageRoadAnnotation,
    attributes: dict,
) -> ImageRoadAnnotation:
    return replace(
        record,
        annotation_status="review_required",
        **attributes,
    )


def annotation_entries(
    record: ImageRoadAnnotation,
) -> tuple[tuple[str, str, str], ...]:
    entries = []

    for region in record.road_regions:
        entries.append(
            (
                "region",
                region.region_id,
                f"{region.region_id} | {region.material}",
            )
        )

    for marking in record.road_markings:
        entries.append(
            (
                "marking",
                marking.marking_id,
                (f"{marking.marking_id} | {marking.color} | {marking.pattern}"),
            )
        )

    return tuple(entries)


class RoadAnnotationGUI:
    """Tkinter interface for manual road annotation."""

    def __init__(
        self,
        root: tk.Tk,
        session: RoadAnnotationSession,
        save_callback: Callable | None = None,
    ):
        self.root = root
        self.session = session
        self.save_callback = save_callback

        self.drawing = RoadDrawingState()

        self.viewport = None
        self.image = None
        self.photo = None
        self.loaded_path = None
        self.rendered_size = None

        self.entries = ()
        self.selected_annotation = None

        self.show_overlays = tk.BooleanVar(
            root,
            value=True,
        )

        self.status_variable = tk.StringVar(root)
        self.progress_variable = tk.StringVar(root)
        self.assessment_variable = tk.StringVar(root)
        self.drawing_variable = tk.StringVar(root)

        self.buttons = {}

        self.root.title("Geoinference - Road Annotation Editor")

        self.root.geometry("1280x800")
        self.root.minsize(900, 650)

        self._build_interface()
        self._bind_events()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close,
        )

        self.refresh()

    def _button(
        self,
        parent,
        key,
        label,
        command,
        pack_options=None,
    ):
        button = ttk.Button(
            parent,
            text=label,
            command=lambda: self._execute(command),
        )

        button.pack(
            **(
                pack_options
                or {
                    "fill": "x",
                    "padx": 4,
                    "pady": 2,
                }
            )
        )

        self.buttons[key] = button

        return button

    def _build_interface(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(self.root)

        toolbar.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=6,
            pady=6,
        )

        toolbar_buttons = (
            ("previous", "Previous", self.previous_image),
            ("next", "Next", self.next_image),
            (
                "unverified",
                "Next unverified",
                self.next_unverified,
            ),
            ("undo", "Undo", self.undo),
            ("redo", "Redo", self.redo),
            ("save", "Save", self.save),
            ("verify", "Verify", self.verify),
        )

        for key, label, command in toolbar_buttons:
            self._button(
                toolbar,
                key,
                label,
                command,
                {
                    "side": "left",
                    "padx": 3,
                },
            )

        ttk.Label(
            toolbar,
            textvariable=self.progress_variable,
        ).pack(
            side="right",
            padx=6,
        )

        content = ttk.Frame(self.root)

        content.grid(
            row=1,
            column=0,
            sticky="nsew",
            padx=6,
        )

        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            content,
            background="#171717",
            highlightthickness=0,
        )

        self.canvas.grid(
            row=0,
            column=0,
            sticky="nsew",
        )

        sidebar = ttk.Frame(content)

        sidebar.grid(
            row=0,
            column=1,
            sticky="ns",
            padx=(8, 0),
        )

        drawing_frame = ttk.LabelFrame(
            sidebar,
            text="Drawing controls",
        )

        drawing_frame.pack(
            fill="x",
            pady=(0, 6),
        )

        drawing_buttons = (
            (
                "polygon",
                "New road polygon",
                self.start_polygon,
            ),
            (
                "polyline",
                "New road marking",
                self.start_polyline,
            ),
            (
                "finish_segment",
                "Finish segment",
                self.finish_segment,
            ),
            (
                "finish_geometry",
                "Finish geometry",
                self.finish_geometry,
            ),
            (
                "remove_point",
                "Remove last point",
                self.remove_point,
            ),
            (
                "reopen_segment",
                "Reopen last segment",
                self.reopen_segment,
            ),
            (
                "cancel",
                "Cancel drawing",
                self.cancel_drawing,
            ),
        )

        for key, label, command in drawing_buttons:
            self._button(
                drawing_frame,
                key,
                label,
                command,
            )

        ttk.Label(
            drawing_frame,
            textvariable=self.drawing_variable,
            wraplength=240,
        ).pack(
            fill="x",
            padx=4,
            pady=5,
        )

        annotation_frame = ttk.LabelFrame(
            sidebar,
            text="Existing annotations",
        )

        annotation_frame.pack(
            fill="both",
            expand=True,
            pady=6,
        )

        self.annotation_list = tk.Listbox(
            annotation_frame,
            width=34,
            height=6,
            exportselection=False,
        )

        self.annotation_list.pack(
            fill="both",
            expand=True,
            padx=4,
            pady=4,
        )

        self._button(
            annotation_frame,
            "edit",
            "Edit attributes",
            self.edit_annotation,
        )

        self._button(
            annotation_frame,
            "delete",
            "Delete selected annotation",
            self.delete_annotation,
        )

        assessment_frame = ttk.LabelFrame(
            sidebar,
            text="Image assessment",
        )

        assessment_frame.pack(
            fill="x",
            pady=6,
        )

        self._button(
            assessment_frame,
            "visibility",
            "Visibility and image notes",
            self.edit_visibility,
        )

        self._button(
            assessment_frame,
            "driving_side",
            "Observed driving side",
            self.edit_driving_side,
        )

        self._button(
            assessment_frame,
            "reset",
            "Reset current image",
            self.reset_image,
        )

        ttk.Checkbutton(
            sidebar,
            text="Show annotation overlays",
            variable=self.show_overlays,
            command=self.render,
        ).pack(
            anchor="w",
            padx=4,
            pady=4,
        )

        footer = ttk.Frame(self.root)

        footer.grid(
            row=2,
            column=0,
            sticky="ew",
            padx=6,
            pady=6,
        )

        ttk.Label(
            footer,
            textvariable=self.assessment_variable,
            wraplength=1000,
        ).pack(
            anchor="w",
            pady=2,
        )

        ttk.Label(
            footer,
            textvariable=self.status_variable,
            wraplength=1000,
        ).pack(
            anchor="w",
            pady=2,
        )

    def _bind_events(self):
        self.canvas.bind(
            "<Configure>",
            self._on_resize,
        )

        self.canvas.bind(
            "<Button-1>",
            self._on_click,
        )

        self.annotation_list.bind(
            "<<ListboxSelect>>",
            self._on_selection,
        )

        self.root.bind(
            "<Escape>",
            lambda event: self._execute(self.cancel_drawing),
        )

        self.root.bind(
            "<Control-s>",
            lambda event: self._execute(self.save),
        )

        self.root.bind(
            "<Control-z>",
            lambda event: self._execute(self.undo),
        )

        self.root.bind(
            "<Control-y>",
            lambda event: self._execute(self.redo),
        )

    def _execute(self, command):
        try:
            command()

        except (ValueError, OSError) as error:
            messagebox.showerror(
                "Annotation error",
                str(error),
                parent=self.root,
            )

        finally:
            self.refresh()

    def _require_no_draft(self):
        if self.drawing.is_active:
            raise ValueError("Finish or cancel the current drawing first.")

    def _load_image(self):
        path = self.session.current_record.image_path

        if self.loaded_path == path and self.image is not None:
            return

        self.image = None
        self.photo = None
        self.viewport = None
        self.loaded_path = None
        self.rendered_size = None

        try:
            self.image = load_annotation_image(path)

        except (OSError, ValueError):
            self.canvas.delete("all")

            self.canvas.create_text(
                20,
                20,
                anchor="nw",
                fill="white",
                text=(
                    "Unable to decode image.\n"
                    "Check the image file or select another image."
                ),
            )

            return

        self.loaded_path = path

    def _on_resize(self, event):
        self.render()

    def _on_click(self, event):
        if not self.drawing.is_active:
            return

        if self.viewport is None:
            return

        point = CanvasPoint(
            event.x,
            event.y,
        )

        if not self.viewport.contains(point):
            return

        try:
            self.drawing.add_canvas_point(
                point,
                self.viewport,
            )

        except ValueError as error:
            self.status_variable.set(str(error))
            return

        self.render()
        self._update_controls()

    def _on_selection(self, event):
        selection = self.annotation_list.curselection()

        if not selection:
            self.selected_annotation = None

        else:
            kind, identifier, _ = self.entries[selection[0]]

            self.selected_annotation = (
                kind,
                identifier,
            )

        self.render()
        self._update_controls()

    def _draw_vertices(self, coordinates, color):
        for index in range(0, len(coordinates), 2):
            x = coordinates[index]
            y = coordinates[index + 1]

            self.canvas.create_oval(
                x - 3,
                y - 3,
                x + 3,
                y + 3,
                fill=color,
                outline="#171717",
            )

    def _draw_geometry(
        self,
        points,
        color,
        closed=False,
        vertices=False,
        width=2,
    ):
        coordinates = canvas_coordinates(
            points,
            self.viewport,
        )

        if closed and len(points) >= 3:
            self.canvas.create_polygon(
                *coordinates,
                fill="",
                outline=color,
                width=width,
            )

        elif len(points) >= 2:
            self.canvas.create_line(
                *coordinates,
                fill=color,
                width=width,
            )

        if vertices:
            self._draw_vertices(
                coordinates,
                color,
            )

    def render(self):
        if self.image is None:
            return

        width = max(
            1,
            self.canvas.winfo_width(),
        )

        height = max(
            1,
            self.canvas.winfo_height(),
        )

        self.viewport = ImageViewport(
            image_width=self.image.width,
            image_height=self.image.height,
            canvas_width=width,
            canvas_height=height,
        )

        if self.photo is None or self.rendered_size != self.viewport.display_size:
            resized = self.image.resize(
                self.viewport.display_size,
                Image.Resampling.LANCZOS,
            )

            self.photo = ImageTk.PhotoImage(
                resized,
                master=self.root,
            )

            self.rendered_size = self.viewport.display_size

        self.canvas.delete("all")

        self.canvas.create_image(
            self.viewport.left,
            self.viewport.top,
            image=self.photo,
            anchor="nw",
        )

        if self.show_overlays.get():
            record = self.session.current_record

            for region in record.road_regions:
                selected = self.selected_annotation == (
                    "region",
                    region.region_id,
                )

                self._draw_geometry(
                    region.polygon.points,
                    SELECTED_COLOR if selected else ROAD_COLOR,
                    closed=True,
                    vertices=selected,
                    width=3 if selected else 2,
                )

            for marking in record.road_markings:
                selected = self.selected_annotation == (
                    "marking",
                    marking.marking_id,
                )

                for segment in marking.polylines:
                    self._draw_geometry(
                        segment.points,
                        (SELECTED_COLOR if selected else MARKING_COLOR),
                        vertices=selected,
                        width=3 if selected else 2,
                    )

        for segment in self.drawing.segments:
            self._draw_geometry(
                segment.points,
                DRAFT_COLOR,
                vertices=True,
            )

        if self.drawing.points:
            self._draw_geometry(
                self.drawing.points,
                DRAFT_COLOR,
                vertices=True,
            )

    def _refresh_annotation_list(self):
        self.entries = annotation_entries(self.session.current_record)

        self.annotation_list.delete(0, "end")

        selected_index = None

        for index, (kind, identifier, label) in enumerate(self.entries):
            self.annotation_list.insert(
                "end",
                label,
            )

            if self.selected_annotation == (
                kind,
                identifier,
            ):
                selected_index = index

        if selected_index is None:
            self.selected_annotation = None

        else:
            self.annotation_list.selection_set(selected_index)

    def _update_controls(self):
        active = self.drawing.is_active
        available = self.image is not None

        selected = self.selected_annotation is not None

        states = {
            "previous": (not active and self.session.has_previous),
            "next": (not active and self.session.has_next),
            "unverified": (
                not active and self.session.verified_count < self.session.image_count
            ),
            "undo": (not active and self.session.can_undo),
            "redo": (not active and self.session.can_redo),
            "save": (not active and self.save_callback is not None),
            "verify": not active and available,
            "polygon": not active and available,
            "polyline": not active and available,
            "finish_segment": (self.drawing.can_finish_segment),
            "finish_geometry": (
                self.drawing.can_finish_polygon or self.drawing.can_finish_marking
            ),
            "remove_point": (self.drawing.can_remove_point),
            "reopen_segment": (
                self.drawing.mode == "polyline"
                and not self.drawing.points
                and bool(self.drawing.segments)
            ),
            "cancel": active,
            "edit": not active and selected and available,
            "delete": not active and selected,
            "visibility": not active and available,
            "driving_side": not active and available,
            "reset": not active,
        }

        for key, enabled in states.items():
            self.buttons[key].configure(state="normal" if enabled else "disabled")

        if active:
            self.drawing_variable.set(
                f"Mode: {self.drawing.mode}\n"
                f"Points: {self.drawing.point_count} | "
                f"Segments: {self.drawing.segment_count}"
            )

        else:
            self.drawing_variable.set("Select a drawing mode to begin.")

    def refresh(self):
        self._load_image()
        self._refresh_annotation_list()

        record = self.session.current_record

        self.progress_variable.set(
            f"Image {self.session.current_index + 1} / {self.session.image_count}"
        )

        self.assessment_variable.set(
            f"Road: {record.road_visibility} | "
            f"Markings: {record.marking_visibility} | "
            f"Driving side: {record.driving_side.side}"
        )

        dirty = "Unsaved changes" if self.session.is_dirty else "No unsaved changes"

        image_status = " | Image unavailable" if self.image is None else ""

        self.status_variable.set(
            f"{record.annotation_status} | {dirty} | "
            f"Verified: {self.session.verified_count}"
            f" / {self.session.image_count}"
            f"{image_status}"
        )

        self._update_controls()
        self.render()

    def start_polygon(self):
        if self.image is None:
            raise ValueError("No decoded image available")

        self.drawing.start_polygon()
        self.selected_annotation = None

    def start_polyline(self):
        if self.image is None:
            raise ValueError("No decoded image available")

        self.drawing.start_polyline()
        self.selected_annotation = None

    def finish_segment(self):
        self.drawing.finish_segment()

    def remove_point(self):
        self.drawing.remove_last_point()

    def reopen_segment(self):
        self.drawing.reopen_last_segment()

    def cancel_drawing(self):
        if not self.drawing.is_active:
            return

        if self.drawing.has_geometry:
            confirmed = messagebox.askyesno(
                "Discard drawing?",
                "Discard all unfinished geometry?",
                parent=self.root,
            )

            if not confirmed:
                return

        self.drawing.cancel()

    def finish_geometry(self):
        if self.drawing.mode == "polygon":
            preview_polygon(self.drawing)

            attributes = region_dialog(self.root)

            if attributes is None:
                return

            region = commit_region(
                self.session,
                self.drawing,
                attributes,
            )

            self.selected_annotation = (
                "region",
                region.region_id,
            )

        elif self.drawing.mode == "polyline":
            preview_marking(self.drawing)

            attributes = marking_dialog(self.root)

            if attributes is None:
                return

            marking = commit_marking(
                self.session,
                self.drawing,
                attributes,
            )

            self.selected_annotation = (
                "marking",
                marking.marking_id,
            )

        else:
            raise ValueError("No active drawing")

    def previous_image(self):
        self._require_no_draft()
        self.session.previous_image()
        self.selected_annotation = None

    def next_image(self):
        self._require_no_draft()
        self.session.next_image()
        self.selected_annotation = None

    def next_unverified(self):
        self._require_no_draft()

        record = self.session.next_unverified_image()

        if record is None:
            messagebox.showinfo(
                "Annotation progress",
                "All images are verified.",
                parent=self.root,
            )

        self.selected_annotation = None

    def undo(self):
        self._require_no_draft()
        self.session.undo()
        self.selected_annotation = None

    def redo(self):
        self._require_no_draft()
        self.session.redo()
        self.selected_annotation = None

    def edit_annotation(self):
        self._require_no_draft()

        if self.image is None:
            raise ValueError("No decoded image available")

        if self.selected_annotation is None:
            raise ValueError("Select an annotation first")

        kind, identifier = self.selected_annotation

        if kind == "region":
            region = self.session.get_road_region(identifier)

            attributes = region_dialog(
                self.root,
                region,
            )

            if attributes is not None:
                self.session.update_road_region(
                    identifier,
                    **attributes,
                )

        else:
            marking = self.session.get_road_marking(identifier)

            attributes = marking_dialog(
                self.root,
                marking,
            )

            if attributes is not None:
                self.session.update_road_marking(
                    identifier,
                    **attributes,
                )

    def delete_annotation(self):
        self._require_no_draft()

        if self.selected_annotation is None:
            raise ValueError("Select an annotation first")

        kind, identifier = self.selected_annotation

        confirmed = messagebox.askyesno(
            "Delete annotation?",
            f"Delete {identifier}?",
            parent=self.root,
        )

        if not confirmed:
            return

        if kind == "region":
            self.session.delete_road_region(identifier)

        else:
            self.session.delete_road_marking(identifier)

        self.selected_annotation = None

    def edit_visibility(self):
        self._require_no_draft()

        if self.image is None:
            raise ValueError("No decoded image available")

        attributes = visibility_dialog(
            self.root,
            self.session.current_record,
        )

        if attributes is None:
            return

        self.session.set_image_assessment(
            road_visibility=attributes["road_visibility"],
            marking_visibility=attributes["marking_visibility"],
            image_notes=attributes["image_notes"],
            limitations=attributes["limitations"],
        )

    def edit_driving_side(self):
        self._require_no_draft()

        if self.image is None:
            raise ValueError("No decoded image available")

        attributes = driving_side_dialog(
            self.root,
            self.session.current_record,
        )

        if attributes is not None:
            self.session.set_driving_side(
                **attributes,
            )

    def verify(self):
        self._require_no_draft()

        if self.image is None:
            raise ValueError("Cannot verify an undecoded image")

        confirmed = messagebox.askyesno(
            "Verify annotation?",
            "Confirm that all visible road regions and "
            "markings have been reviewed, and that "
            "driving-side labels are based only on "
            "visible evidence.",
            parent=self.root,
        )

        if confirmed:
            self.session.verify_current()

    def reset_image(self):
        self._require_no_draft()

        confirmed = messagebox.askyesno(
            "Reset image?",
            "Remove all annotations and assessments for the current image?",
            parent=self.root,
        )

        if confirmed:
            self.session.reset_current()
            self.selected_annotation = None

    def save(self):
        self._require_no_draft()

        if self.save_callback is None:
            raise ValueError("Persistence has not been configured")

        self.save_callback(self.session.dataset)

        self.session.mark_saved()

    def close(self):
        if self.drawing.is_active:
            self.cancel_drawing()

            if self.drawing.is_active:
                return

        if self.session.is_dirty:
            if self.save_callback is None:
                confirmed = messagebox.askyesno(
                    "Unsaved annotations",
                    "Close without saving annotations?",
                    parent=self.root,
                )

                if not confirmed:
                    return

            else:
                choice = messagebox.askyesnocancel(
                    "Unsaved annotations",
                    "Save changes before closing?",
                    parent=self.root,
                )

                if choice is None:
                    return

                if choice:
                    try:
                        self.save()

                    except (ValueError, OSError) as error:
                        messagebox.showerror(
                            "Save failed",
                            str(error),
                            parent=self.root,
                        )

                        return

        self.root.destroy()
