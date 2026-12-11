import tkinter as tk
from dataclasses import replace
from tkinter import simpledialog, ttk

from src.evaluation.road_annotation import (
    DRIVING_SIDE_VALUES,
    MARKING_COLOR_VALUES,
    MARKING_PATTERN_VALUES,
    MARKING_ROLE_VALUES,
    MARKING_VISIBILITY_VALUES,
    ROAD_MATERIAL_VALUES,
    ROAD_VISIBILITY_VALUES,
    VISIBILITY_LIMITATIONS,
    DrivingSideAnnotation,
)


class AnnotationDialog(simpledialog.Dialog):
    """Collect categorical attributes, limitations and notes."""

    def __init__(
        self,
        parent,
        title,
        choices,
        notes=None,
        limitations=(),
        validator=None,
        show_limitations=True,
    ):
        self.choices = choices
        self.initial_notes = notes or {}
        self.initial_limitations = limitations
        self.validator = validator
        self.show_limitations = show_limitations

        self.variables = {}
        self.note_widgets = {}
        self.limitation_variables = {}

        self.result = None
        self._validated_result = None

        super().__init__(parent, title)

    def body(self, master):
        master.columnconfigure(1, weight=1)

        row = 0
        first_widget = None

        for name, (label, values, initial) in self.choices.items():
            ttk.Label(
                master,
                text=label,
            ).grid(
                row=row,
                column=0,
                sticky="w",
                padx=6,
                pady=4,
            )

            variable = tk.StringVar(
                master,
                value=initial,
            )

            widget = ttk.Combobox(
                master,
                textvariable=variable,
                values=sorted(values),
                state="readonly",
                width=25,
            )

            widget.grid(
                row=row,
                column=1,
                sticky="ew",
                padx=6,
                pady=4,
            )

            self.variables[name] = variable

            if first_widget is None:
                first_widget = widget

            row += 1

        if self.show_limitations:
            frame = ttk.LabelFrame(
                master,
                text="Visibility limitations",
            )

            frame.grid(
                row=row,
                column=0,
                columnspan=2,
                sticky="ew",
                padx=6,
                pady=8,
            )

            for index, limitation in enumerate(sorted(VISIBILITY_LIMITATIONS)):
                variable = tk.BooleanVar(
                    master,
                    value=limitation in self.initial_limitations,
                )

                ttk.Checkbutton(
                    frame,
                    text=limitation.replace("_", " "),
                    variable=variable,
                ).grid(
                    row=index // 3,
                    column=index % 3,
                    sticky="w",
                    padx=4,
                    pady=2,
                )

                self.limitation_variables[limitation] = variable

            row += 1

        for name, (label, initial) in self.initial_notes.items():
            ttk.Label(
                master,
                text=label,
            ).grid(
                row=row,
                column=0,
                columnspan=2,
                sticky="w",
                padx=6,
                pady=(6, 2),
            )

            row += 1

            widget = tk.Text(
                master,
                width=48,
                height=4,
                wrap="word",
            )

            widget.insert("1.0", initial)

            widget.grid(
                row=row,
                column=0,
                columnspan=2,
                sticky="ew",
                padx=6,
                pady=4,
            )

            self.note_widgets[name] = widget

            if first_widget is None:
                first_widget = widget

            row += 1

        self.error_variable = tk.StringVar(master)

        ttk.Label(
            master,
            textvariable=self.error_variable,
            foreground="#b91c1c",
            wraplength=380,
        ).grid(
            row=row,
            column=0,
            columnspan=2,
            sticky="ew",
            padx=6,
            pady=4,
        )

        return first_widget

    def validate(self):
        self._validated_result = None

        result = {name: variable.get() for name, variable in self.variables.items()}

        result.update(
            {
                name: widget.get("1.0", "end-1c")
                for name, widget in self.note_widgets.items()
            }
        )

        if self.show_limitations:
            selected = {
                name
                for name, variable in self.limitation_variables.items()
                if variable.get()
            }

            preserved = tuple(
                name for name in self.initial_limitations if name in selected
            )

            added = tuple(sorted(selected.difference(preserved)))

            result["limitations"] = (
                *preserved,
                *added,
            )

        try:
            if self.validator is not None:
                self.validator(result)

        except ValueError as error:
            self.error_variable.set(str(error))
            return False

        self._validated_result = result
        self.error_variable.set("")

        return True

    def apply(self):
        self.result = self._validated_result


def validate_image_assessment(record, values):
    """Validate an assessment without modifying the original record."""

    if all(getattr(record, name) == value for name, value in values.items()):
        return record

    return replace(
        record,
        annotation_status="review_required",
        **values,
    )


def validate_driving_side_assessment(record, values):
    """Validate driving-side evidence and record consistency."""

    if values["side"] in {"left", "right"} and not values["notes"].strip():
        raise ValueError(
            "Determinate driving side requires visible "
            "traffic evidence and explanatory notes."
        )

    driving_side = DrivingSideAnnotation(
        side=values["side"],
        notes=values["notes"],
    )

    if driving_side == record.driving_side:
        return record

    return replace(
        record,
        annotation_status="review_required",
        driving_side=driving_side,
    )


def region_dialog(parent, region=None):
    dialog = AnnotationDialog(
        parent=parent,
        title="Road region attributes",
        choices={
            "material": (
                "Road material",
                ROAD_MATERIAL_VALUES,
                region.material if region else "unknown",
            ),
        },
        notes={
            "notes": (
                "Region notes",
                region.notes if region else "",
            ),
        },
        limitations=region.limitations if region else (),
    )

    return dialog.result


def marking_dialog(parent, marking=None):
    dialog = AnnotationDialog(
        parent=parent,
        title="Road marking attributes",
        choices={
            "color": (
                "Color",
                MARKING_COLOR_VALUES,
                marking.color if marking else "unknown",
            ),
            "pattern": (
                "Pattern",
                MARKING_PATTERN_VALUES,
                marking.pattern if marking else "unknown",
            ),
            "role": (
                "Role",
                MARKING_ROLE_VALUES,
                marking.role if marking else "unknown",
            ),
        },
        notes={
            "notes": (
                "Marking notes",
                marking.notes if marking else "",
            ),
        },
        limitations=marking.limitations if marking else (),
    )

    return dialog.result


def visibility_dialog(parent, record):
    def validate(values):
        validate_image_assessment(
            record,
            values,
        )

    dialog = AnnotationDialog(
        parent=parent,
        title="Image visibility assessment",
        choices={
            "road_visibility": (
                "Road visibility",
                ROAD_VISIBILITY_VALUES,
                record.road_visibility,
            ),
            "marking_visibility": (
                "Marking visibility",
                MARKING_VISIBILITY_VALUES,
                record.marking_visibility,
            ),
        },
        notes={
            "image_notes": (
                "Image notes",
                record.image_notes,
            ),
        },
        limitations=record.limitations,
        validator=validate,
    )

    return dialog.result


def driving_side_dialog(parent, record):
    def validate(values):
        validate_driving_side_assessment(
            record,
            values,
        )

    dialog = AnnotationDialog(
        parent=parent,
        title="Observed driving side",
        choices={
            "side": (
                "Driving side",
                DRIVING_SIDE_VALUES,
                record.driving_side.side,
            ),
        },
        notes={
            "notes": (
                "Describe visible traffic evidence",
                record.driving_side.notes,
            ),
        },
        validator=validate,
        show_limitations=False,
    )

    return dialog.result
