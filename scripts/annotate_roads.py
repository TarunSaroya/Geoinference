import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from src.evaluation.road_annotation import RoadAnnotationDataset
from src.evaluation.road_annotation_dataset import load_road_annotations
from src.evaluation.road_annotation_session import RoadAnnotationSession
from src.evaluation.road_annotation_writer import save_road_annotations


def resolve_repository_path(
    path: Path,
    root: Path,
) -> Path:
    """Resolve a path without allowing access outside the repository."""

    candidate = path if path.is_absolute() else root / path

    if candidate.is_symlink():
        raise ValueError("Symbolic links are not supported")

    resolved = candidate.resolve()

    if not resolved.is_relative_to(root):
        raise ValueError(f"Path resolves outside the repository: {path}")

    return resolved


def validate_dataset_identity(
    original: RoadAnnotationDataset,
    working: RoadAnnotationDataset,
) -> None:
    """Ensure a working dataset belongs to the original annotation queue."""

    original_metadata = (
        original.schema_version,
        original.dataset_type,
        original.source_manifest,
        original.source_split,
        original.path_base,
    )

    working_metadata = (
        working.schema_version,
        working.dataset_type,
        working.source_manifest,
        working.source_split,
        working.path_base,
    )

    if original_metadata != working_metadata:
        raise ValueError("Working dataset metadata differs from the original queue")

    original_images = tuple(
        (record.image_id, record.image_path) for record in original.records
    )

    working_images = tuple(
        (record.image_id, record.image_path) for record in working.records
    )

    if original_images != working_images:
        raise ValueError("Working dataset images differ from the original queue")


@dataclass(frozen=True, slots=True)
class AnnotationWorkspace:
    """Validated paths and original dataset for an annotation session."""

    root: Path
    input_path: Path
    output_path: Path
    original_dataset: RoadAnnotationDataset
    require_complete_split: bool = False

    def validate_output_path(self) -> None:
        output = resolve_repository_path(
            self.output_path,
            self.root,
        )

        if output != self.output_path:
            raise ValueError("Annotation output path has changed")

        if output == self.input_path:
            raise ValueError("Input and output annotation paths must be different")

        if output.suffix.lower() != ".json":
            raise ValueError("Annotation output must be a JSON file")

        if output.exists():
            if not output.is_file():
                raise ValueError("Annotation output must be a regular file")

            if os.path.samefile(
                self.input_path,
                output,
            ):
                raise ValueError("Output refers to the original annotation file")

        protected_paths = {
            self.original_dataset.source_manifest,
            *(record.image_path for record in self.original_dataset.records),
        }

        if output in protected_paths:
            raise ValueError("Cannot overwrite a source manifest or image")


class WorkspacePersistence:
    """Persist a working dataset while protecting its original queue."""

    def __init__(
        self,
        workspace: AnnotationWorkspace,
        resumed: bool = False,
    ) -> None:
        self.workspace = workspace
        self._has_saved = resumed

    @property
    def has_saved(self) -> bool:
        return self._has_saved

    def __call__(
        self,
        dataset: RoadAnnotationDataset,
    ) -> Path:
        self.workspace.validate_output_path()

        validate_dataset_identity(
            self.workspace.original_dataset,
            dataset,
        )

        destination = save_road_annotations(
            dataset=dataset,
            output_path=self.workspace.output_path,
            root=self.workspace.root,
            overwrite=self._has_saved,
            require_verified=False,
            require_complete_split=(self.workspace.require_complete_split),
        )

        self._has_saved = True

        return destination


@dataclass(slots=True)
class AnnotationLaunchState:
    workspace: AnnotationWorkspace
    session: RoadAnnotationSession
    persistence: WorkspacePersistence
    resumed: bool


def prepare_annotation_workspace(
    input_path: Path,
    output_path: Path,
    root: Path | None = None,
    resume: bool = False,
    require_complete_split: bool = False,
) -> AnnotationLaunchState:
    """Prepare a validated annotation session without starting Tkinter."""

    repository_root = (root if root is not None else Path.cwd()).resolve()

    if not repository_root.is_dir():
        raise ValueError("Repository root must be an existing directory")

    original_path = resolve_repository_path(
        input_path,
        repository_root,
    )

    working_path = resolve_repository_path(
        output_path,
        repository_root,
    )

    if original_path == working_path:
        raise ValueError("Input and output annotation paths must be different")

    original_dataset = load_road_annotations(
        annotation_path=original_path,
        root=repository_root,
        check_images=True,
        check_manifest=True,
        require_complete_split=require_complete_split,
    )

    workspace = AnnotationWorkspace(
        root=repository_root,
        input_path=original_path,
        output_path=working_path,
        original_dataset=original_dataset,
        require_complete_split=require_complete_split,
    )

    workspace.validate_output_path()

    if resume:
        if not working_path.is_file():
            raise FileNotFoundError(
                f"Working annotation file does not exist: {working_path}"
            )

        dataset = load_road_annotations(
            annotation_path=working_path,
            root=repository_root,
            check_images=True,
            check_manifest=True,
            require_complete_split=require_complete_split,
        )

        validate_dataset_identity(
            original_dataset,
            dataset,
        )

    else:
        if working_path.exists():
            raise FileExistsError(
                "Working annotation file already exists. Use --resume to continue it."
            )

        dataset = original_dataset

    session = RoadAnnotationSession(dataset)

    if resume:
        for index, record in enumerate(dataset.records):
            if not record.is_verified:
                session.select_image(index)
                break

    persistence = WorkspacePersistence(
        workspace=workspace,
        resumed=resume,
    )

    return AnnotationLaunchState(
        workspace=workspace,
        session=session,
        persistence=persistence,
        resumed=resume,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Launch the Geoinference manual road annotation editor."),
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Original annotation queue JSON file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Separate working annotation JSON file.",
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root. Defaults to the current directory.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing working annotation dataset.",
    )

    parser.add_argument(
        "--require-complete-split",
        action="store_true",
        help="Require annotations to cover the complete manifest split.",
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate the workspace without launching the GUI.",
    )

    return parser


def print_workspace_summary(
    state: AnnotationLaunchState,
) -> None:
    workspace = state.workspace
    session = state.session

    print("Road annotation workspace")
    print("-" * 40)
    print(f"Input: {workspace.input_path}")
    print(f"Output: {workspace.output_path}")
    print(f"Split: {session.dataset.source_split}")
    print(f"Images: {session.image_count}")
    print(f"Verified: {session.verified_count}")
    print(f"Resume: {state.resumed}")
    print(f"Complete split required: {workspace.require_complete_split}")
    print(f"Starting image: {session.current_index + 1}/{session.image_count}")
    print("Workspace validation: PASSED")


def launch_gui(
    state: AnnotationLaunchState,
) -> None:
    import tkinter as tk

    from src.evaluation.road_annotation_gui import RoadAnnotationGUI

    root = tk.Tk()

    try:
        editor = RoadAnnotationGUI(
            root=root,
            session=state.session,
            save_callback=state.persistence,
        )

        editor.root.mainloop()

    finally:
        try:
            if root.winfo_exists():
                root.destroy()

        except tk.TclError:
            pass


def main(
    argv: list[str] | None = None,
) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)

    try:
        state = prepare_annotation_workspace(
            input_path=arguments.input,
            output_path=arguments.output,
            root=arguments.root,
            resume=arguments.resume,
            require_complete_split=(arguments.require_complete_split),
        )

    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(
            1,
            f"Workspace validation failed: {error}\n",
        )

    print_workspace_summary(state)

    if arguments.check_only:
        print("GUI launch skipped.")
        return 0

    try:
        launch_gui(state)

    except (ValueError, OSError, ImportError) as error:
        parser.exit(
            1,
            f"Unable to launch annotation editor: {error}\n",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
