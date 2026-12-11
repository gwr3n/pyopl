import json
import os
import queue
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from pyopl import pyopl_ide_bootstrap
from pyopl.pyopl_ide_bootstrap import (
    OPLIDE,
    _EditorGutter,
    _FdLogRedirector,
    _find_fold_regions,
    _ForegroundOperation,
    _format_solve_results,
    _QueueTextWriter,
)


class DummyVar:
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class DummyText:
    def __init__(self, value=""):
        self.value = value
        self.deleted = False
        self.inserted = []
        self.config_calls = []

    def get(self, *_args):
        return self.value

    def delete(self, *_args):
        self.deleted = True
        self.value = ""

    def insert(self, *_args):
        text = _args[1] if len(_args) > 1 else _args[-1]
        self.inserted.append(text)
        self.value += text

    def configure(self, **kwargs):
        self.config_calls.append(kwargs)

    def config(self, **kwargs):
        self.configure(**kwargs)


class ChunkedDummyText(DummyText):
    def count(self, *_args):
        if len(_args) > 1 and _args[1] != "end-1c":
            return (int(_args[1].split(".")[1]) - int(_args[0].split(".")[1]),)
        return (len(self.value),)

    def index(self, position):
        if position == "end-1c":
            return f"1.{len(self.value)}"
        base, _, advance = position.partition(" + ")
        offset = int(base.split(".")[1]) + (int(advance.split()[0]) if advance else 0)
        return f"1.{min(len(self.value), offset)}"

    def compare(self, first, op, second):
        left, right = int(first.split(".")[1]), int(second.split(".")[1])
        return left < right if op == "<" else left > right

    def get(self, start="1.0", end="end-1c"):
        if end in ("end-1c", pyopl_ide_bootstrap.tk.END):
            return self.value
        first = int(start.split(".")[1])
        last = int(end.split(".")[1])
        return self.value[first:last]


class ExistingDummyText(DummyText):
    def __init__(self, value=""):
        super().__init__(value)
        self.seen = False
        self.destroyed = False
        self.tags = []

    def winfo_exists(self):
        return True

    def see(self, *_args):
        self.seen = True

    def destroy(self):
        self.destroyed = True

    def tag_configure(self, *args, **kwargs):
        self.tags.append((args, kwargs))


class EditorText(DummyText):
    def __init__(self, value, insert_line=1, selection=None):
        super().__init__(value)
        self.insert_line = insert_line
        self.selection = selection
        self.selection_ranges = []

    def index(self, index):
        if index == "insert":
            return f"{self.insert_line}.0"
        if index == "sel.first":
            if self.selection is None:
                raise pyopl_ide_bootstrap.tk.TclError()
            return self._selection_index(self.selection[0])
        if index == "sel.last":
            if self.selection is None:
                raise pyopl_ide_bootstrap.tk.TclError()
            return self._selection_index(self.selection[1])
        return index

    @staticmethod
    def _selection_index(value):
        return str(value) if "." in str(value) else f"{value}.0"

    def get(self, start, end):
        lines = self.value.split("\n")
        first_line = int(start.split(".")[0]) - 1
        last_line = int(end.split(".")[0])
        return "\n".join(lines[first_line:last_line])

    def delete(self, start, end):
        lines = self.value.split("\n")
        lines[int(start.split(".")[0]) - 1] = ""
        self.value = "\n".join(lines)

    def insert(self, start, text):
        lines = self.value.split("\n")
        lines[int(start.split(".")[0]) - 1] = text
        self.value = "\n".join(lines)

    def replace(self, start, end, text):
        lines = self.value.split("\n")
        first_line = int(start.split(".")[0]) - 1
        last_line = int(end.split(".")[0])
        lines[first_line:last_line] = text.split("\n")
        self.value = "\n".join(lines)

    def tag_add(self, tag, start, end):
        if tag == "sel":
            self.selection_ranges.append((start, end))


class TestIDEUtilitiesMore(unittest.TestCase):
    def test_large_data_save_writes_chunks_then_replaces_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "large.dat"
            path.write_text("previous", encoding="utf-8")
            text = ChunkedDummyText("x" * 1_100_000)
            editor = pyopl_ide_bootstrap._EditorBufferState(
                path=str(path), saved_text="previous", marked_tab_text="Data: large.dat • "
            )
            dialog = mock.Mock()
            bar = mock.MagicMock()
            host = mock.Mock()
            host.data_text = text
            host._file_progress_dialog.return_value = (dialog, mock.Mock(), bar, mock.Mock())
            host._write_editor_chunks.side_effect = lambda *args, **kwargs: OPLIDE._write_editor_chunks(host, *args, **kwargs)

            OPLIDE._save_editor_to_path(host, editor, text, mock.Mock(), str(path), "Data")
            self.assertEqual(path.read_text(encoding="utf-8"), "previous")
            host._get_editor_text.assert_not_called()
            for _ in range(12):
                if dialog.destroy.called:
                    break
                dialog.after.call_args.args[1]()

            dialog.destroy.assert_called_once_with()
            self.assertEqual(path.read_text(encoding="utf-8"), text.value)
            self.assertEqual(editor.saved_text, text.value)
            self.assertEqual(editor.saved_stat[0], path.stat().st_size)
            self.assertIsNone(editor.marked_tab_text)
            bar.__setitem__.assert_any_call("value", 100)

    def test_large_save_failures_preserve_destination_and_editor_baseline(self):
        for stage in ("create", "stream", "replace"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "large.dat"
                destination.write_text("previous", encoding="utf-8")
                editor = pyopl_ide_bootstrap._EditorBufferState(path=str(destination), saved_text="previous")
                host, dialog = mock.Mock(), mock.Mock()
                host._file_progress_dialog.return_value = (dialog, mock.Mock(), mock.MagicMock(), mock.Mock())
                text = ChunkedDummyText("x" * 1_100_000)
                host.data_text = text
                error = OSError(f"{stage} failed")
                with (
                    mock.patch.object(pyopl_ide_bootstrap.messagebox, "showerror") as show_error,
                    self.assertLogs(pyopl_ide_bootstrap.__name__, level="ERROR"),
                ):
                    if stage == "create":
                        with mock.patch.object(pyopl_ide_bootstrap.tempfile, "NamedTemporaryFile", side_effect=error):
                            OPLIDE._save_editor_to_path(host, editor, text, mock.Mock(), str(destination), "Data")
                    elif stage == "stream":
                        host._write_editor_chunks.side_effect = error
                        OPLIDE._save_editor_to_path(host, editor, text, mock.Mock(), str(destination), "Data")
                    else:
                        OPLIDE._save_editor_to_path(host, editor, text, mock.Mock(), str(destination), "Data")
                        complete = host._write_editor_chunks.call_args.args[4]
                        with mock.patch.object(pyopl_ide_bootstrap.os, "replace", side_effect=error):
                            complete(text.value)
                self.assertIn(str(error), show_error.call_args.args[1])
                dialog.destroy.assert_called_once()
                host._save_session.assert_not_called()
                self.assertEqual(editor.saved_text, "previous")
                self.assertEqual(destination.read_text(encoding="utf-8"), "previous")
                self.assertEqual(list(destination.parent.iterdir()), [destination])

    def test_chunked_save_preserves_unicode_without_implicit_newline(self):
        if os.environ.get("PYOPL_UNICODE_SAVE_TEST") != "1":
            result = subprocess.run(
                [sys.executable, "-m", "unittest", f"test.test_pyopl_ide_more.TestIDEUtilitiesMore.{self._testMethodName}"],
                env={**os.environ, "PYOPL_UNICODE_SAVE_TEST": "1"},
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return
        tk = pyopl_ide_bootstrap.tk
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        root.withdraw()
        value = "α😀β\n" * 300_000
        widget = tk.Text(root)
        widget.insert("1.0", value)
        dialog = mock.Mock()
        bar = mock.MagicMock()
        completed = mock.Mock()
        failed = mock.Mock()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unicode.mod"
            OPLIDE._write_editor_chunks(mock.Mock(), widget, path, dialog, bar, completed, failed, capture_text=True)
            for _ in range(20):
                if completed.called or failed.called:
                    break
                dialog.after.call_args.args[1]()
            failed.assert_not_called()
            completed.assert_called_once_with(value)
            self.assertEqual(path.read_text(encoding="utf-8"), value)

    def test_stopping_large_save_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "large.mod"
            path.write_text("previous", encoding="utf-8")
            text = ChunkedDummyText("x" * 1_100_000)
            dialog = mock.Mock()
            stop_button = mock.Mock()
            host = mock.Mock()
            host.data_text = mock.Mock()
            host._file_progress_dialog.return_value = (dialog, mock.Mock(), mock.MagicMock(), stop_button)
            host._write_editor_chunks.side_effect = lambda *args, **kwargs: OPLIDE._write_editor_chunks(host, *args, **kwargs)

            OPLIDE._save_editor_to_path(host, pyopl_ide_bootstrap._EditorBufferState(), text, mock.Mock(), str(path), "Model")
            dialog.after.call_args.args[1]()
            stop_button.config.call_args.kwargs["command"]()

            self.assertEqual(path.read_text(encoding="utf-8"), "previous")
            self.assertEqual(list(Path(directory).iterdir()), [path])
            dialog.after_cancel.assert_called_once()

    def test_large_export_stages_data_and_replaces_output_after_worker_completes(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "output.lp"
            destination.write_text("previous", encoding="utf-8")
            host = mock.Mock()
            host.model_text = ChunkedDummyText("dvar float x; minimize x;")
            host.data_text = ChunkedDummyText(" " * 1_100_000)
            original_get = host.data_text.get

            def chunk_only(start, end):
                if end == pyopl_ide_bootstrap.tk.END:
                    raise AssertionError("read entire data on GUI thread")
                return original_get(start, end)

            host.data_text.get = mock.Mock(side_effect=chunk_only)
            host._model_editor_state = pyopl_ide_bootstrap._EditorBufferState()
            host._ensure_no_active_operation.return_value = True
            host.solver.get.return_value = "highs"
            host._export_model_with_progress.side_effect = lambda *args: OPLIDE._export_model_with_progress(host, *args)
            host._write_editor_chunks.side_effect = lambda *args, **kwargs: OPLIDE._write_editor_chunks(host, *args, **kwargs)
            dialog = mock.Mock()
            host._file_progress_dialog.return_value = (dialog, mock.Mock(), mock.MagicMock(), mock.Mock())
            messages = mock.Mock()
            messages.get_nowait.return_value = ("done", None)
            context = mock.Mock()
            context.Queue.return_value = messages
            process = context.Process.return_value
            process.pid = 123
            process.is_alive.return_value = False

            def finish_worker():
                Path(context.Process.call_args.kwargs["args"][3]).write_text("generated", encoding="utf-8")

            process.start.side_effect = finish_worker
            with (
                mock.patch.object(pyopl_ide_bootstrap.filedialog, "asksaveasfilename", return_value=str(destination)),
                mock.patch.object(pyopl_ide_bootstrap.multiprocessing, "get_context", return_value=context),
            ):
                OPLIDE.export_model(host)
                self.assertEqual(destination.read_text(encoding="utf-8"), "previous")
                for _ in range(16):
                    if dialog.destroy.called:
                        break
                    dialog.after.call_args.args[1]()

            self.assertEqual(destination.read_text(encoding="utf-8"), "generated")
            self.assertGreater(host.data_text.get.call_count, 1)
            self.assertEqual(host.status_var.set.call_args.args[0], f"Exported model to {destination}")

    def test_stopping_large_export_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "output.mps"
            destination.write_text("previous", encoding="utf-8")
            host = mock.Mock()
            host.data_text = ChunkedDummyText(" " * 1_100_000)
            host._write_editor_chunks.side_effect = lambda *args, **kwargs: OPLIDE._write_editor_chunks(host, *args, **kwargs)
            dialog = mock.Mock()
            stop_button = mock.Mock()
            host._file_progress_dialog.return_value = (dialog, mock.Mock(), mock.MagicMock(), stop_button)

            OPLIDE._export_model_with_progress(host, str(destination), "highs", "minimize 0;", None)
            dialog.after.call_args.args[1]()
            stop_button.config.call_args.kwargs["command"]()

            self.assertEqual(destination.read_text(encoding="utf-8"), "previous")
            self.assertEqual(list(Path(directory).iterdir()), [destination])
            dialog.after_cancel.assert_called_once()

    def test_stopping_export_worker_terminates_it_and_preserves_output(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "output.lp"
            destination.write_text("previous", encoding="utf-8")
            host = mock.Mock()
            dialog = mock.Mock()
            stop_button = mock.Mock()
            host._file_progress_dialog.return_value = (dialog, mock.Mock(), mock.MagicMock(), stop_button)
            context = mock.Mock()
            process = context.Process.return_value
            process.pid = 123
            process.is_alive.side_effect = [True, False]
            with mock.patch.object(pyopl_ide_bootstrap.multiprocessing, "get_context", return_value=context):
                OPLIDE._export_model_with_progress(host, str(destination), "highs", "minimize 0;", "value = 1;")
                process.start.assert_called_once_with()
                data_path = Path(context.Process.call_args.kwargs["args"][1])
                self.assertEqual(data_path.read_text(encoding="utf-8"), "value = 1;")
                stop_button.config.call_args.kwargs["command"]()

            process.terminate.assert_called_once_with()
            self.assertEqual(destination.read_text(encoding="utf-8"), "previous")
            self.assertEqual(list(Path(directory).iterdir()), [destination])

    def test_large_export_worker_failure_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "output.lp"
            destination.write_text("previous", encoding="utf-8")
            host = mock.Mock()
            host.data_text = ChunkedDummyText(" " * 1_100_000)
            host._write_editor_chunks.side_effect = lambda *args, **kwargs: OPLIDE._write_editor_chunks(host, *args, **kwargs)
            dialog = mock.Mock()
            host._file_progress_dialog.return_value = (dialog, mock.Mock(), mock.MagicMock(), mock.Mock())
            context = mock.Mock()
            context.Queue.return_value.get_nowait.return_value = ("error", ("ValueError", "invalid model", "trace"))
            process = context.Process.return_value
            process.pid = 123
            process.is_alive.return_value = False
            with (
                mock.patch.object(pyopl_ide_bootstrap.multiprocessing, "get_context", return_value=context),
                mock.patch.object(pyopl_ide_bootstrap.messagebox, "showerror") as showerror,
            ):
                OPLIDE._export_model_with_progress(host, str(destination), "highs", "minimize 0;", None)
                for _ in range(12):
                    if dialog.destroy.called:
                        break
                    dialog.after.call_args.args[1]()

            self.assertEqual(destination.read_text(encoding="utf-8"), "previous")
            self.assertIn("invalid model", showerror.call_args.args[1])
            self.assertEqual(list(Path(directory).iterdir()), [destination])

    def test_export_rejects_blank_model_cancelled_picker_and_unsupported_extension(self):
        host = mock.Mock()
        host._ensure_no_active_operation.return_value = True
        host._model_editor_state = pyopl_ide_bootstrap._EditorBufferState()
        host.model_text = ChunkedDummyText(" \n")
        host.data_text = ChunkedDummyText("")
        with (
            mock.patch.object(pyopl_ide_bootstrap.filedialog, "asksaveasfilename", side_effect=["", "output.txt"]) as picker,
            mock.patch.object(pyopl_ide_bootstrap.messagebox, "showwarning") as warn,
        ):
            OPLIDE.export_model(host)
            picker.assert_not_called()
            warn.assert_called_once_with("Export model", "Model editor is empty.")

            host.model_text = ChunkedDummyText("minimize 0;")
            warn.reset_mock()
            OPLIDE.export_model(host)
            warn.assert_not_called()
            OPLIDE.export_model(host)
            self.assertIn("supported export extension", warn.call_args.args[1])
        host._export_model_with_progress.assert_not_called()

    def test_export_cleans_staging_when_worker_cannot_start(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "output.lp"
            destination.write_text("previous", encoding="utf-8")
            host, dialog, context = mock.Mock(), mock.Mock(), mock.Mock()
            host._file_progress_dialog.return_value = (dialog, mock.Mock(), mock.MagicMock(), mock.Mock())
            context.Process.return_value.start.side_effect = RuntimeError("could not launch worker")
            with (
                mock.patch.object(pyopl_ide_bootstrap.multiprocessing, "get_context", return_value=context),
                mock.patch.object(pyopl_ide_bootstrap.messagebox, "showerror") as show_error,
                self.assertLogs(pyopl_ide_bootstrap.__name__, level="ERROR"),
            ):
                OPLIDE._export_model_with_progress(host, str(destination), "highs", "minimize 0;", "")
            self.assertIn("could not launch worker", show_error.call_args.args[1])
            dialog.after.assert_not_called()
            dialog.destroy.assert_called_once()
            context.Queue.return_value.close.assert_called_once()
            self.assertEqual(destination.read_text(encoding="utf-8"), "previous")
            self.assertEqual(list(destination.parent.iterdir()), [destination])

    def test_export_rejects_unusable_worker_results_without_replacing_destination(self):
        for response, expected in (
            (("unexpected", None), "Invalid export worker message"),
            (("done", None), "FileNotFoundError"),
            (None, "exited unexpectedly (code 7)"),
        ):
            with self.subTest(response=response), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "output.lp"
                destination.write_text("previous", encoding="utf-8")
                host, dialog, context = mock.Mock(), mock.Mock(), mock.Mock()
                host._file_progress_dialog.return_value = (dialog, mock.Mock(), mock.MagicMock(), mock.Mock())
                messages, process = context.Queue.return_value, context.Process.return_value
                process.pid = 123
                process.exitcode = 7
                process.is_alive.return_value = False
                if response is None:
                    messages.get_nowait.side_effect = [queue.Empty, queue.Empty]
                    process.is_alive.side_effect = [True, False, False]
                else:
                    messages.get_nowait.return_value = response
                with (
                    mock.patch.object(pyopl_ide_bootstrap.multiprocessing, "get_context", return_value=context),
                    mock.patch.object(pyopl_ide_bootstrap.messagebox, "showerror") as show_error,
                    self.assertLogs(pyopl_ide_bootstrap.__name__, level="ERROR"),
                ):
                    OPLIDE._export_model_with_progress(host, str(destination), "highs", "minimize 0;", "")
                    dialog.after.call_args.args[1]()
                    if response is None:
                        dialog.destroy.assert_not_called()
                        dialog.after.call_args.args[1]()
                self.assertIn(expected, show_error.call_args.args[1])
                dialog.destroy.assert_called_once()
                messages.close.assert_called_once()
                self.assertEqual(destination.read_text(encoding="utf-8"), "previous")
                self.assertEqual(list(Path(directory).iterdir()), [destination])

    def test_export_worker_writes_model_before_reporting_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "source.mod"
            data = Path(directory) / "source.dat"
            model.write_text("dvar float+ x; minimize x; subject to { x >= 1; }", encoding="utf-8")
            data.write_text("", encoding="utf-8")
            for extension in (".py", ".lp", ".mps"):
                with self.subTest(extension=extension):
                    output = Path(directory) / f"output{extension}"
                    messages = mock.Mock()
                    pyopl_ide_bootstrap._export_file_worker(str(model), str(data), "highs", str(output), messages)
                    self.assertGreater(output.stat().st_size, 0)
                    messages.put.assert_called_once_with(("done", None))

            failed_output = Path(directory) / "missing.lp"
            failed_messages = mock.Mock()
            pyopl_ide_bootstrap._export_file_worker(
                str(Path(directory) / "missing.mod"), str(data), "highs", str(failed_output), failed_messages
            )
            self.assertEqual(failed_messages.put.call_args.args[0][0], "error")
            self.assertFalse(failed_output.exists())

    def test_editor_tabs_follow_modified_events_and_saves(self):
        tk = pyopl_ide_bootstrap.tk
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        root.withdraw()
        notebook = pyopl_ide_bootstrap.ttk.Notebook(root)
        model_frame = pyopl_ide_bootstrap.ttk.Frame(notebook)
        data_frame = pyopl_ide_bootstrap.ttk.Frame(notebook)
        notebook.add(model_frame, text="Model")
        notebook.add(data_frame, text="Data: original.dat")
        model = tk.Text(model_frame, undo=True)
        data = tk.Text(data_frame, undo=True)
        host = SimpleNamespace(
            model_text=model,
            data_text=data,
            model_frame=model_frame,
            data_frame=data_frame,
            editor_notebook=notebook,
            _model_editor_state=pyopl_ide_bootstrap._EditorBufferState(),
            _data_editor_state=pyopl_ide_bootstrap._EditorBufferState(),
            _get_editor_text=lambda widget: widget.get("1.0", "end-1c"),
            _save_session=mock.Mock(),
        )
        host._update_editor_tab = lambda widget: OPLIDE._update_editor_tab(host, widget)
        for widget in (model, data):
            widget.bind("<<Modified>>", lambda event: OPLIDE._on_editor_modified(host, event.widget))

        model.insert("1.0", "model")
        data.insert("1.0", "data")
        root.update()
        self.assertEqual(notebook.tab(model_frame, "text"), "Model • ")
        self.assertEqual(notebook.tab(data_frame, "text"), "Data: original.dat • ")

        model.edit_undo()
        root.update()
        self.assertEqual(notebook.tab(model_frame, "text"), "Model")
        self.assertEqual(notebook.tab(data_frame, "text"), "Data: original.dat • ")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "saved.dat")
            OPLIDE._save_editor_to_path(host, host._data_editor_state, data, data_frame, path, "Data")
            self.assertEqual(notebook.tab(data_frame, "text"), "Data: saved.dat")
            data.insert("end", " more")
            root.update()
            self.assertEqual(notebook.tab(data_frame, "text"), "Data: saved.dat • ")
            with (
                mock.patch.object(pyopl_ide_bootstrap, "open", side_effect=OSError("disk full"), create=True),
                mock.patch.object(pyopl_ide_bootstrap.messagebox, "showerror"),
            ):
                OPLIDE._save_editor_to_path(host, host._data_editor_state, data, data_frame, path, "Data")
            self.assertEqual(notebook.tab(data_frame, "text"), "Data: saved.dat • ")
            data.delete("1.0", "end")
            data.insert("1.0", "data")
            root.update()
            self.assertEqual(notebook.tab(data_frame, "text"), "Data: saved.dat")

    def test_large_data_tab_marker_clears_when_text_returns_to_saved_baseline(self):
        baseline = "x" * (pyopl_ide_bootstrap.MAX_HIGHLIGHT_CHARS + 2 * pyopl_ide_bootstrap.DIRTY_TAB_CHECK_CHARS_PER_IDLE)
        data = ChunkedDummyText(baseline)
        notebook = mock.Mock()
        labels = {"data": "Data: large.dat"}
        notebook.tab.side_effect = lambda frame, option=None, **kwargs: (
            labels.update({frame: kwargs["text"]}) if kwargs else labels[frame]
        )
        scheduled = []

        def schedule(_delay, callback, *args):
            scheduled.append((callback, args))
            return f"after-{len(scheduled)}"

        def schedule_idle(callback, *args):
            scheduled.append((callback, args))
            return f"after-{len(scheduled)}"

        host = SimpleNamespace(
            model_text=DummyText(),
            data_text=data,
            model_frame="model",
            data_frame="data",
            editor_notebook=notebook,
            _data_editor_state=pyopl_ide_bootstrap._EditorBufferState(saved_text=baseline),
            after=schedule,
            after_idle=schedule_idle,
            after_cancel=mock.Mock(),
            _get_editor_text=lambda widget: widget.get("1.0", "end-1c"),
            _text_too_large_for_highlight=lambda widget: OPLIDE._text_too_large_for_highlight(host, widget),
        )

        data.value = baseline + " edit"
        OPLIDE._update_editor_tab(host, data)
        self.assertEqual(labels["data"], "Data: large.dat • ")

        data.value = baseline
        while scheduled:
            callback, args = scheduled.pop(0)
            callback(*args)

        self.assertEqual(labels["data"], "Data: large.dat")
        self.assertIsNone(host._data_editor_state.marked_tab_text)

        data.value = baseline[:-1] + "y"
        OPLIDE._update_editor_tab(host, data)
        while scheduled:
            callback, args = scheduled.pop(0)
            callback(*args)

        self.assertEqual(labels["data"], "Data: large.dat • ")
        self.assertIsNotNone(host._data_editor_state.marked_tab_text)

    def test_opened_data_is_clean_until_edited(self):
        class ModifiedText(ChunkedDummyText):
            modified = False

            def insert(self, *args):
                super().insert(*args)
                self.modified = True

            def delete(self, *args):
                super().delete(*args)
                self.modified = True

            def edit_modified(self, value=None):
                if value is not None:
                    self.modified = value
                return self.modified

        model = ModifiedText()
        data = ModifiedText()
        notebook = mock.Mock()
        labels = {"model": "Model", "data": "Data"}
        notebook.tab.side_effect = lambda frame, option=None, **kwargs: (
            labels.update({frame: kwargs["text"]}) if kwargs else labels[frame]
        )
        host = SimpleNamespace(
            model_text=model,
            data_text=data,
            model_frame="model",
            data_frame="data",
            editor_notebook=notebook,
            data_gutter=mock.Mock(),
            _model_editor_state=pyopl_ide_bootstrap._EditorBufferState(),
            _data_editor_state=pyopl_ide_bootstrap._EditorBufferState(),
            after=mock.Mock(return_value="dirty-check"),
            after_idle=mock.Mock(return_value="dirty-check-idle"),
            after_cancel=mock.Mock(),
            _get_editor_text=lambda widget: widget.get("1.0", "end-1c"),
            _store_fold_state=mock.Mock(),
            _restore_fold_state=mock.Mock(),
            _update_caret_position=mock.Mock(),
            highlight=mock.Mock(),
            on_tab_changed=mock.Mock(),
            _save_session=mock.Mock(),
        )
        host._update_editor_tab = lambda widget: OPLIDE._update_editor_tab(host, widget)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "imported.dat"
            path.write_text("x" * 20_000, encoding="utf-8")
            OPLIDE._open_data_path(host, str(path), confirm_changes=False)
            OPLIDE._on_editor_modified(host, data)
            self.assertEqual(labels["data"], "Data: imported.dat")
            self.assertIsNone(host._data_editor_state.marked_tab_text)

            data.insert("end", "y")
            OPLIDE._on_editor_modified(host, data)
            self.assertEqual(labels["data"], "Data: imported.dat • ")
            OPLIDE._save_editor_to_path(host, host._data_editor_state, data, "data", str(path), "Data")
            self.assertIsNone(host._data_editor_state.marked_tab_text)
            data.insert("end", "z")
            OPLIDE._on_editor_modified(host, data)
            OPLIDE._open_data_path(host, str(path), confirm_changes=False)
            OPLIDE._on_editor_modified(host, data)
            self.assertEqual(labels["data"], "Data: imported.dat")
            self.assertIsNone(host._data_editor_state.marked_tab_text)

    def test_editor_tab_preserves_snapshot_and_bullet_in_filename(self):
        notebook = mock.Mock()
        labels = {"model": "Model: example • ", "data": "Data: session snapshot"}
        notebook.tab.side_effect = lambda frame, option=None, **kwargs: (
            labels.update({frame: kwargs["text"]}) if kwargs else labels[frame]
        )
        model, data = DummyText("edited"), DummyText("snapshot")
        host = SimpleNamespace(
            model_text=model,
            data_text=data,
            model_frame="model",
            data_frame="data",
            editor_notebook=notebook,
            _model_editor_state=pyopl_ide_bootstrap._EditorBufferState(),
            _data_editor_state=pyopl_ide_bootstrap._EditorBufferState(),
            _get_editor_text=lambda widget: widget.get(),
        )
        OPLIDE._update_editor_tab(host, model)
        OPLIDE._update_editor_tab(host, data)
        self.assertEqual(labels["model"], "Model: example •  • ")
        self.assertEqual(labels["data"], "Data: session snapshot • ")
        model.value = ""
        OPLIDE._update_editor_tab(host, model)
        self.assertEqual(labels["model"], "Model: example • ")

    def test_standard_edit_event_targets_focused_widget(self):
        focused_widget = mock.Mock()
        ide = OPLIDE.__new__(OPLIDE)
        ide.focus_get = mock.Mock(return_value=focused_widget)

        ide._generate_edit_event("<<Copy>>")

        focused_widget.event_generate.assert_called_once_with("<<Copy>>")

    def test_editor_toggle_shortcuts_do_not_replace_standard_copy(self):
        ide = OPLIDE.__new__(OPLIDE)
        ide.bind_all = mock.Mock()

        with mock.patch.object(pyopl_ide_bootstrap.sys, "platform", "darwin"):
            ide._bind_shortcuts()

        bindings = {call.args[0]: call.args[1] for call in ide.bind_all.call_args_list}
        self.assertIs(bindings["<Control-slash>"].__func__, OPLIDE._toggle_comment)
        self.assertIs(bindings["<Command-slash>"].__func__, OPLIDE._toggle_comment)
        self.assertIs(bindings["<Control-period>"].__func__, OPLIDE._toggle_paragraph)
        self.assertIs(bindings["<Command-period>"].__func__, OPLIDE._toggle_paragraph)
        self.assertIs(bindings["<Control-bracketright>"].__func__, OPLIDE._indent_lines)
        self.assertIs(bindings["<Command-bracketright>"].__func__, OPLIDE._indent_lines)
        self.assertIs(bindings["<Control-bracketleft>"].__func__, OPLIDE._unindent_lines)
        self.assertIs(bindings["<Command-bracketleft>"].__func__, OPLIDE._unindent_lines)
        self.assertNotIn("<Control-c>", bindings)
        self.assertNotIn("<Command-c>", bindings)

    def test_selected_editor_lines_respect_end_exclusive_selection(self):
        ide = OPLIDE.__new__(OPLIDE)

        for selection, expected in [(("1.0", "3.0"), (1, 2)), (("1.0", "3.1"), (1, 3))]:
            with self.subTest(selection=selection):
                text_widget = EditorText("alpha\nbeta\ngamma", selection=selection)
                self.assertEqual(ide._selected_editor_line_numbers(text_widget), expected)

        text_widget = EditorText("alpha\nbeta\ngamma", insert_line=2)
        self.assertEqual(ide._selected_editor_line_numbers(text_widget), (2, 2))

    def test_active_line_highlight_tracks_caret_and_hides_for_selection(self):
        tk = pyopl_ide_bootstrap.tk
        text_widget = mock.Mock()
        text_widget.tag_ranges.return_value = ()
        ide = OPLIDE.__new__(OPLIDE)

        OPLIDE._update_active_line_highlight(ide, text_widget)
        text_widget.tag_remove.assert_called_once_with("CURRENT_LINE", "1.0", tk.END)
        text_widget.tag_add.assert_called_once_with("CURRENT_LINE", "insert linestart", "insert lineend +1c")

        text_widget.reset_mock()
        text_widget.tag_ranges.return_value = ("1.1", "1.3")
        OPLIDE._update_active_line_highlight(ide, text_widget)
        text_widget.tag_remove.assert_called_once_with("CURRENT_LINE", "1.0", tk.END)
        text_widget.tag_add.assert_not_called()

    def test_toggle_comment_uses_hash_and_selected_lines(self):
        ide = OPLIDE.__new__(OPLIDE)
        ide.model_text = EditorText("  alpha\n// beta\n# gamma", selection=("1.0", "2.1"))
        ide.data_text = EditorText("")
        ide._get_active_text_widget = lambda: ide.model_text
        ide._on_text_change = mock.Mock()

        ide._toggle_comment()
        self.assertEqual(ide.model_text.value, "#   alpha\n# // beta\n# gamma")
        self.assertEqual(ide.model_text.selection_ranges, [("1.0", "2.end")])
        ide._toggle_comment()
        self.assertEqual(ide.model_text.value, "  alpha\n// beta\n# gamma")

    def test_toggle_paragraph_comments_and_toggles_section_marker(self):
        ide = OPLIDE.__new__(OPLIDE)
        ide.model_text = EditorText("alpha\n# beta\n# § gamma", insert_line=1)
        ide.data_text = EditorText("")
        ide._get_active_text_widget = lambda: ide.model_text
        ide._on_text_change = mock.Mock()

        ide._toggle_paragraph()
        self.assertEqual(ide.model_text.value, "# § alpha\n# beta\n# § gamma")
        ide.model_text.selection = ("1.0", "3.1")
        ide._toggle_paragraph()
        self.assertEqual(ide.model_text.value, "# alpha\n# § beta\n# gamma")

        ide.model_text.value = "#   § spaced"
        ide.model_text.selection = None
        ide._toggle_paragraph()
        self.assertEqual(ide.model_text.value, "# spaced")

        ide.model_text.value = "  indented"
        ide._toggle_paragraph()
        self.assertEqual(ide.model_text.value, "# §   indented")
        ide._toggle_paragraph()
        self.assertEqual(ide.model_text.value, "#   indented")

    def test_indent_and_unindent_selected_lines(self):
        ide = OPLIDE.__new__(OPLIDE)
        ide.model_text = EditorText("alpha\n  beta\n\tgammma", selection=("1.0", "3.1"))
        ide.data_text = EditorText("")
        ide._get_active_text_widget = lambda: ide.model_text
        ide._on_text_change = mock.Mock()

        ide._indent_lines()
        self.assertEqual(ide.model_text.value, "    alpha\n      beta\n    \tgammma")
        ide._unindent_lines()
        self.assertEqual(ide.model_text.value, "alpha\n  beta\n\tgammma")

        ide.model_text.selection = None
        ide.model_text.insert_line = 3
        ide._unindent_lines()
        self.assertEqual(ide.model_text.value, "alpha\n  beta\ngammma")

    def test_format_solve_results_includes_solution_iis_stats_and_message(self):
        output = _format_solve_results(
            {
                "status": "INFEASIBLE",
                "objective_value": 3,
                "solution": {"x": 1},
                "iis": {
                    "constraints": [{"name": "limit"}],
                    "bounds": [{"name": "x", "kind": "lower"}, "y"],
                    "error": "details unavailable",
                },
                "stats": {"nodes": 4},
                "message": "Finished",
            },
            "gurobi",
        )

        self.assertEqual(
            output,
            "\nSolver: gurobi\n"
            "\nStatus: INFEASIBLE\n"
            "Objective: 3\n"
            "Solution:\n"
            "  x: 1\n"
            "\nIrreducible Infeasible Subsystem (IIS):\n"
            "  Constraints:\n"
            "    limit\n"
            "  Variable bounds:\n"
            "    x (lower)\n"
            "    y\n"
            "  IIS error: details unavailable\n"
            "\nSolver Statistics (from 'stats' field):\n"
            "  nodes: 4\n"
            "\nMessage: Finished\n",
        )

    def test_format_model_error_is_concise(self):
        output = _format_solve_results(
            {
                "status": "MODEL_ERROR",
                "message": "index 2 of 'shipment' can exceed its declared range",
            },
            "gurobi",
        )

        self.assertIn("Status: MODEL_ERROR", output)
        self.assertIn("Model validation issue", output)
        self.assertIn("index 2 of 'shipment'", output)
        self.assertIn("j < N", output)
        self.assertNotIn("No detailed solver statistics", output)

    def test_format_interrupted_result_distinguishes_incumbent_from_optimum(self):
        output = _format_solve_results(
            {"status": "INTERRUPTED", "objective_value": 4, "solution": {"x": 4}, "stats": {"NodeCount": 3}},
            "gurobi",
        )
        self.assertIn("Best solution found (not proven optimal):\n  x: 4", output)
        self.assertIn("NodeCount: 3", output)
        no_solution = _format_solve_results({"status": "INTERRUPTED", "stats": {"mip_node_count": 1}}, "highs")
        self.assertIn("No incumbent solution found before interruption.", no_solution)

    def test_find_fold_regions_uses_explicit_section_markers(self):
        text = """// ordinary comment
// § Variables
dvar float x;
/* § Objective */
minimize x;
subject to {
    // § Bounds
    // ordinary comment with a } brace
    forall(i in items) {
        label == "// § not a marker";
    }
    x >= 0;
}
# § Data
value = 1;
"""

        self.assertEqual(_find_fold_regions(text), {2: 3, 4: 5, 7: 12, 14: 15})

    def test_find_fold_regions_ends_section_at_next_marker_in_same_block(self):
        text = """subject to {
    // § First
    x >= 0;
    # § Second
    x <= 1;
}
"""

        self.assertEqual(_find_fold_regions(text), {2: 3, 4: 5})

    def test_find_fold_regions_stops_objective_before_subject_to_block(self):
        text = """// § Objective
// Objective: minimize fixed ordering and holding costs.
minimize TotalCost:
  sum(t in Periods) (setupCost[t] * orderPlaced[t]);

subject to {
  // § Inventory-balance constraints
  forall(t in Periods)
    orderQuantity[t] - endingInventory[t] == demand[t];
}
"""

        self.assertEqual(_find_fold_regions(text), {1: 4, 7: 9})

    def test_find_fold_regions_keeps_non_constraint_braces_in_section(self):
        text = """// § Parameters
{int} periods = {1, 2, 3};
int demand[periods] = [4, 5, 6];
// § Objective
minimize sum(t in periods) demand[t];
"""

        self.assertEqual(_find_fold_regions(text), {1: 3, 4: 5})

    def test_find_fold_regions_keeps_directly_following_brace_block_whole(self):
        text = """// § Constraints
subject to {
    // § First
    x >= 0;

    // § Repeated bounds
    forall(i in items) {
        // § Lower bound
        x[i] >= 0;

        // § Upper bound
        x[i] <= 1;
    }
}
"""

        self.assertEqual(_find_fold_regions(text), {1: 14, 3: 4, 6: 13, 8: 9, 11: 12})

    def test_find_fold_regions_leaves_trailing_blank_lines_expanded(self):
        top_level_text = (
            """// § Variables
dvar float x;

"""
            "   \n"
            """// § Objective
minimize x;

"""
            "   \n"
        )
        block_text = (
            """subject to {
    // § Bounds
    x >= 0;

"""
            "   \n"
            """}
"""
        )

        self.assertEqual(_find_fold_regions(top_level_text), {1: 2, 5: 6})
        self.assertEqual(_find_fold_regions(block_text), {2: 3})

    def test_find_fold_regions_ignores_unmarked_comments_and_inline_markers(self):
        text = """subject to {
    // first comment line
    // second comment line
    forall(i in items) {
        label == "// § not a marker";
    }
    x >= 0; // § inline marker
}
"""

        self.assertEqual(_find_fold_regions(text), {})

    def test_editor_gutter_toggles_folded_text_range(self):
        class FoldText:
            def __init__(self):
                self.added = []

            def tag_remove(self, *args):
                pass

            def tag_configure(self, *args, **kwargs):
                pass

            def tag_add(self, *args):
                self.added.append(args)

        gutter = _EditorGutter.__new__(_EditorGutter)
        gutter.text_widget = FoldText()
        gutter.fold_regions = {2: 6}
        gutter.folded_lines = set()
        gutter.schedule_redraw = mock.Mock()

        self.assertTrue(gutter.toggle_fold(2))
        self.assertEqual(gutter.folded_lines, {2})
        self.assertEqual(gutter.text_widget.added, [("CODE_FOLD", "3.0", "7.0")])
        self.assertTrue(gutter.toggle_fold(2))
        self.assertEqual(gutter.folded_lines, set())
        self.assertFalse(gutter.toggle_fold(99))

    def test_editor_gutter_hides_fold_control_space_without_sections(self):
        canvas = mock.Mock()
        gutter = _EditorGutter.__new__(_EditorGutter)
        gutter.canvas = canvas

        gutter.fold_regions = {}
        gutter._update_width()
        canvas.configure.assert_called_with(width=_EditorGutter.LINE_NUMBER_WIDTH)

        gutter.fold_regions = {2: 4}
        gutter._update_width()
        canvas.configure.assert_called_with(width=_EditorGutter.FOLDING_WIDTH)

    def test_editor_gutter_expands_for_large_line_numbers(self):
        gutter = _EditorGutter.__new__(_EditorGutter)
        gutter.canvas = mock.Mock()
        gutter.text_widget = mock.Mock()
        gutter.text_widget.index.return_value = "123456.0"
        gutter.text_widget.cget.return_value = ("TkFixedFont", 12)
        gutter.fold_regions = {}
        gutter.folded_lines = set()

        with mock.patch.object(pyopl_ide_bootstrap.tkfont, "Font") as font:
            font.return_value.measure.return_value = 48
            gutter._update_width()

        self.assertEqual(gutter._line_number_right, 52)
        self.assertEqual(gutter._gutter_width, 56)
        gutter.canvas.configure.assert_called_with(width=56)

        gutter.fold_regions = {1: 3}
        gutter._update_width()
        self.assertEqual(gutter._gutter_width, 72)
        self.assertEqual(gutter._fold_marker_x, 60)
        gutter.canvas.configure.assert_called_with(width=72)

    def test_editor_gutter_highlights_active_line_number(self):
        gutter = _EditorGutter.__new__(_EditorGutter)
        gutter.owner = SimpleNamespace(editor_font_family="TkFixedFont", current_font_size=12)
        gutter.text_widget = mock.Mock()
        gutter.text_widget.index.side_effect = lambda index: {
            "end-1c": "10.0",
            "@0,0": "2.0",
            "2.0+1displaylines": "2.0",
        }[index]
        gutter.text_widget.cget.return_value = "TkFixedFont"
        gutter.text_widget.dlineinfo.return_value = (0, 5, 200, 20, 16)
        gutter.text_widget.tag_ranges.return_value = ("2.0", "3.0")
        gutter.canvas = mock.Mock()
        gutter.fold_regions = {}
        gutter.folded_lines = set()
        gutter._line_number_digits = 2
        gutter._line_number_font = "TkFixedFont"
        gutter._line_number_width = _EditorGutter.LINE_NUMBER_WIDTH
        gutter._redraw_after_id = None
        gutter.schedule_redraw = mock.Mock()
        gutter.configure_colors("#ffffff", "#6b7785", "#212529")

        gutter.redraw()

        self.assertEqual(gutter.canvas.create_text.call_args.kwargs["fill"], "#212529")

        gutter.text_widget.tag_ranges.return_value = ()
        gutter.redraw()
        self.assertEqual(gutter.canvas.create_text.call_args.kwargs["fill"], "#6b7785")

    def test_editor_gutter_preserves_fold_after_line_insertions_and_deletions(self):
        original = "// heading\n// § Bounds\nx >= 0;\nx <= 1;\n"
        cases = (
            ("// new heading\n" + original.replace("x >= 0;", "// note\nx >= 0;"), {3: 6}, {3}),
            (original.removeprefix("// heading\n"), {1: 3}, {1}),
        )
        for edited, expected_regions, expected_folded_lines in cases:
            with self.subTest(edited=edited):
                gutter = _EditorGutter.__new__(_EditorGutter)
                gutter.text_widget = mock.Mock()
                gutter.text_widget.get.return_value = edited
                gutter.canvas = mock.Mock()
                gutter.fold_regions = _find_fold_regions(original)
                gutter.folded_lines = {2}
                gutter._fold_text = original
                gutter._apply_folds = mock.Mock()
                gutter.schedule_redraw = mock.Mock()

                gutter.refresh()

                self.assertEqual(gutter.fold_regions, expected_regions)
                self.assertEqual(gutter.folded_lines, expected_folded_lines)
                gutter._apply_folds.assert_called_once_with()

    def test_fold_view_state_restores_by_normalized_file_path(self):
        gutter = SimpleNamespace(
            fold_regions={2: 4, 6: 8},
            folded_lines=set(),
            _apply_folds=mock.Mock(),
            schedule_redraw=mock.Mock(),
        )
        path = "./models/example.mod"
        key = OPLIDE._fold_state_key(path)
        dummy = SimpleNamespace(
            _session_state=pyopl_ide_bootstrap._OutputSessionState(
                fold_view_states={key: {"folded_lines": [2, 99], "edited_at": "2026-08-21T12:00:00+00:00"}}
            )
        )

        OPLIDE._restore_fold_state(dummy, path, gutter)

        self.assertEqual(gutter.folded_lines, {2})
        gutter._apply_folds.assert_called_once_with()
        gutter.schedule_redraw.assert_called_once_with()

    def test_fold_view_state_evicts_least_recently_edited_file_at_limit(self):
        states = {
            OPLIDE._fold_state_key(f"file-{index}.mod"): {
                "folded_lines": [1],
                "edited_at": f"2026-08-21T12:{index:02d}:00+00:00",
            }
            for index in range(pyopl_ide_bootstrap.MAX_FOLD_VIEW_STATES)
        }
        oldest_key = OPLIDE._fold_state_key("file-0.mod")
        newest_path = "newest.mod"
        dummy = SimpleNamespace(_session_state=pyopl_ide_bootstrap._OutputSessionState(fold_view_states=states))
        gutter = SimpleNamespace(folded_lines={3})

        OPLIDE._store_fold_state(dummy, newest_path, gutter, touch=True)

        self.assertEqual(len(dummy._session_state.fold_view_states), pyopl_ide_bootstrap.MAX_FOLD_VIEW_STATES)
        self.assertNotIn(oldest_key, dummy._session_state.fold_view_states)
        self.assertEqual(dummy._session_state.fold_view_states[OPLIDE._fold_state_key(newest_path)]["folded_lines"], [3])

    def test_fold_view_state_load_normalizes_lines_and_enforces_limit(self):
        limit = pyopl_ide_bootstrap.MAX_FOLD_VIEW_STATES
        paths = [f"file-{index}.mod" for index in range(limit + 1)]
        payload = {
            "fold_view_states": {
                path: {"folded_lines": [2, 0, "3", 2], "edited_at": f"{index:04d}"} for index, path in enumerate(paths)
            }
        }

        restored = pyopl_ide_bootstrap._OutputSessionState.normalize_fold_view_states(payload["fold_view_states"])

        self.assertEqual(len(restored), limit)
        self.assertNotIn(OPLIDE._fold_state_key(paths[0]), restored)
        self.assertEqual(restored[OPLIDE._fold_state_key(paths[-1])]["folded_lines"], [2])

    def test_genai_panel_disables_composer_inputs_while_request_is_active(self):
        class Widget:
            def __init__(self):
                self.state = "normal"
                self.items = []

            def configure(self, **kwargs):
                if "state" in kwargs:
                    self.state = kwargs["state"]

            def grid(self):
                pass

            def grid_remove(self):
                pass

            def delete(self, *_args):
                self.items.clear()

            def insert(self, _index, item):
                self.items.append(item)

        widgets = [Widget() for _ in range(6)]
        dummy = SimpleNamespace(
            _active_operation=SimpleNamespace(kind="genai-generate"),
            _exemplar_save_state=pyopl_ide_bootstrap._ExemplarSaveState(),
            _genai_attachments=pyopl_ide_bootstrap._GenAIAttachments(),
            genai_panel_mode_var=DummyVar("generate"),
            genai_prompt_title_var=DummyVar(),
            genai_submit_label_var=DummyVar(),
            genai_attachment_empty_icon=mock.Mock(),
            genai_prompt_text=widgets[0],
            genai_attach_output_check=widgets[1],
            genai_generate_mode_button=widgets[2],
            genai_ask_mode_button=widgets[3],
            genai_attachment_listbox=widgets[4],
            genai_submit_button=widgets[5],
            interrupt_active_operation=mock.Mock(),
            _submit_genai_request=mock.Mock(),
        )
        dummy._refresh_genai_mode_buttons = lambda: OPLIDE._refresh_genai_mode_buttons(dummy)
        dummy._refresh_genai_submit_button = lambda active: OPLIDE._refresh_genai_submit_button(dummy, active)
        dummy._refresh_genai_panel_state = lambda: OPLIDE._refresh_genai_panel_state(dummy)

        OPLIDE._refresh_genai_panel_state(dummy)

        self.assertEqual([widget.state for widget in widgets[:5]], ["disabled"] * 5)
        self.assertEqual(dummy.genai_submit_label_var.value, "Interrupt")
        self.assertEqual(dummy.genai_submit_button.state, "normal")
        dummy.genai_attachment_empty_icon.place.assert_called_once_with(
            relx=0.5, rely=0.5, anchor=pyopl_ide_bootstrap.tk.CENTER
        )

        dummy._genai_attachments.paths.append("/tmp/example.png")
        OPLIDE._refresh_genai_attachment_list(dummy)
        self.assertEqual(dummy.genai_attachment_listbox.items, ["example.png"])
        dummy.genai_attachment_empty_icon.place_forget.assert_called_once_with()

        dummy._genai_attachments.paths.clear()
        OPLIDE._refresh_genai_attachment_list(dummy)
        self.assertEqual(dummy.genai_attachment_listbox.items, [])
        self.assertEqual(dummy.genai_attachment_empty_icon.place.call_count, 2)

        dummy._active_operation = None
        OPLIDE._refresh_genai_panel_state(dummy)

        self.assertEqual([widget.state for widget in widgets], ["normal"] * 6)
        self.assertEqual(dummy.genai_submit_label_var.value, "Generate")

        dummy._active_operation = SimpleNamespace(kind="solve")
        OPLIDE._refresh_genai_panel_state(dummy)

        self.assertEqual(dummy.genai_submit_button.state, "disabled")

    def test_genai_prompt_placeholder_follows_text_edits(self):
        tk = pyopl_ide_bootstrap.tk
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        root.withdraw()
        prompt = tk.Text(root)
        host = SimpleNamespace(
            genai_prompt_text=prompt,
            genai_prompt_title_var=tk.StringVar(value="Describe the optimization problem"),
            genai_panel_mode_var=tk.StringVar(value="generate"),
            _genai_attachments=pyopl_ide_bootstrap._GenAIAttachments(),
            _genai_prompt_placeholder_active=False,
        )
        host._clear_genai_prompt_placeholder = lambda: OPLIDE._clear_genai_prompt_placeholder(host)
        host._refresh_genai_prompt_placeholder = lambda: OPLIDE._refresh_genai_prompt_placeholder(host)
        prompt.bind("<Button-1>", lambda event: OPLIDE._on_genai_prompt_click(host, event))
        host._refresh_genai_prompt_placeholder()
        self.assertEqual(prompt.get("1.0", "end-1c"), host.genai_prompt_title_var.get())
        self.assertTrue(prompt.tag_ranges("genai_placeholder"))
        self.assertIsNone(OPLIDE._collect_genai_prompt_input(host))
        self.assertEqual(OPLIDE._on_genai_prompt_key(host, SimpleNamespace(char="", keysym="Right")), "break")
        self.assertEqual(OPLIDE._on_genai_prompt_click(host, None), "break")

        prompt.mark_set(tk.INSERT, "end-1c")
        prompt.event_generate("<Button-1>", x=200, y=5)
        self.assertEqual(prompt.index(tk.INSERT), "1.0")

        OPLIDE._on_genai_prompt_key(host, SimpleNamespace(char="x", keysym="x"))
        prompt.insert("insert", "x")
        OPLIDE._on_genai_prompt_modified(host, None)
        self.assertEqual(prompt.get("1.0", "end-1c"), "x")
        self.assertFalse(prompt.tag_ranges("genai_placeholder"))
        self.assertEqual(OPLIDE._collect_genai_prompt_input(host), "x")
        self.assertIsNone(OPLIDE._on_genai_prompt_click(host, None))

        prompt.delete("1.0", tk.END)
        OPLIDE._on_genai_prompt_modified(host, None)
        host.genai_prompt_title_var.set("Ask about the current model and data")
        host._refresh_genai_prompt_placeholder()
        self.assertEqual(prompt.get("1.0", "end-1c"), host.genai_prompt_title_var.get())
        host._clear_genai_prompt_placeholder()
        prompt.insert("1.0", "pasted text")
        OPLIDE._on_genai_prompt_modified(host, None)
        self.assertEqual(prompt.get("1.0", "end-1c"), "pasted text")

    def test_editor_drop_routes_model_and_data_paths(self):
        dummy = SimpleNamespace(
            _ensure_no_active_operation=lambda _label: True,
            _dropped_paths=lambda _event: ["/tmp/my model.mod", "/tmp/input.dat"],
            _resolve_editor_replacement=mock.Mock(return_value=True),
            _open_model_path=mock.Mock(),
            _open_data_path=mock.Mock(),
            status_var=DummyVar(),
        )

        result = OPLIDE._on_editor_files_dropped(dummy, SimpleNamespace(data="unused"))

        self.assertEqual(result, "break")
        dummy._resolve_editor_replacement.assert_called_once_with("Open dropped files", model=True, data=True)
        dummy._open_model_path.assert_called_once_with("/tmp/my model.mod", confirm_changes=False)
        dummy._open_data_path.assert_called_once_with("/tmp/input.dat", confirm_changes=False)

    def test_editor_drop_cancellation_does_not_open_any_files(self):
        dummy = SimpleNamespace(
            _ensure_no_active_operation=lambda _label: True,
            _dropped_paths=lambda _event: ["/tmp/model.mod", "/tmp/data.dat"],
            _resolve_editor_replacement=mock.Mock(return_value=False),
            _open_model_path=mock.Mock(),
            _open_data_path=mock.Mock(),
        )
        self.assertEqual(OPLIDE._on_editor_files_dropped(dummy, SimpleNamespace(data="unused")), "break")
        dummy._open_model_path.assert_not_called()
        dummy._open_data_path.assert_not_called()

    def test_editor_drop_imports_single_lp_or_mps(self):
        for source in ("/tmp/model.lp", "/tmp/model.MPS"):
            with self.subTest(source=source):
                host = SimpleNamespace(
                    _dropped_paths=lambda _event: [source],
                    import_model=mock.Mock(),
                    _open_model_path=mock.Mock(),
                    _open_data_path=mock.Mock(),
                    _resolve_editor_replacement=mock.Mock(),
                )
                self.assertEqual(OPLIDE._on_editor_files_dropped(host, SimpleNamespace(data="unused")), "break")
                host.import_model.assert_called_once_with(source)
                host._open_model_path.assert_not_called()
                host._open_data_path.assert_not_called()
                host._resolve_editor_replacement.assert_not_called()

    def test_editor_drop_rejects_mixed_or_multiple_imports(self):
        for paths in (["/tmp/model.lp", "/tmp/input.dat"], ["/tmp/first.lp", "/tmp/second.mps"]):
            with self.subTest(paths=paths):
                host = SimpleNamespace(
                    _dropped_paths=lambda _event: paths,
                    import_model=mock.Mock(),
                    status_var=DummyVar(),
                )
                with mock.patch.object(pyopl_ide_bootstrap.messagebox, "showwarning") as warning:
                    self.assertEqual(OPLIDE._on_editor_files_dropped(host, SimpleNamespace(data="unused")), "break")
                host.import_model.assert_not_called()
                warning.assert_called_once()
                self.assertIn("one LP or MPS file", warning.call_args.args[1])

    def test_editor_notebook_accepts_model_file_drops(self):
        host = SimpleNamespace(
            model_text=mock.Mock(),
            data_text=mock.Mock(),
            editor_notebook=mock.Mock(),
            genai_attachment_listbox=mock.Mock(),
            genai_attachment_empty_icon=mock.Mock(),
            _on_editor_files_dropped=mock.Mock(),
            _on_attachment_files_dropped=mock.Mock(),
        )
        OPLIDE._setup_file_drop_targets(host)
        host.editor_notebook.drop_target_register.assert_called_once_with(pyopl_ide_bootstrap.DND_FILES)
        host.editor_notebook.dnd_bind.assert_called_once_with("<<Drop>>", host._on_editor_files_dropped)

    def test_open_model_shortcut_opens_model_and_stops_event(self):
        dummy = SimpleNamespace(open_model=mock.Mock())

        result = OPLIDE._open_model_shortcut(dummy)

        self.assertEqual(result, "break")
        dummy.open_model.assert_called_once_with()

    def test_open_data_shortcut_opens_data_and_stops_event(self):
        dummy = SimpleNamespace(open_data=mock.Mock())

        result = OPLIDE._open_data_shortcut(dummy)

        self.assertEqual(result, "break")
        dummy.open_data.assert_called_once_with()

    def test_attachment_drop_filters_files_and_renders_pdf(self):
        attachments = pyopl_ide_bootstrap._GenAIAttachments()
        attachments.render_pdf = mock.Mock(return_value=["/tmp/rendered/page_1.png"])
        dummy = SimpleNamespace(
            _genai_attachments=attachments,
            _refresh_genai_attachment_list=mock.Mock(),
        )

        OPLIDE._add_genai_attachment_paths(dummy, ["/tmp/sketch.png", "/tmp/notes.txt", "/tmp/formulation.pdf"])

        self.assertEqual(attachments.paths, ["/tmp/sketch.png", "/tmp/rendered/page_1.png"])
        self.assertEqual(attachments.render_pdf.call_args.args[0], "/tmp/formulation.pdf")
        dummy._refresh_genai_attachment_list.assert_called_once_with()

    def test_mcp_bridge_handler_reads_and_partially_updates_editors(self):
        model = DummyText("old model")
        data = DummyText("old data")
        dummy = SimpleNamespace(
            model_text=model,
            data_text=data,
            status_var=DummyVar(),
            _get_editor_text=lambda widget: widget.get(),
            _on_text_change=mock.Mock(),
            _resolve_editor_replacement=mock.Mock(return_value=True),
        )

        self.assertEqual(
            OPLIDE._handle_ide_bridge_request(dummy, "GET", "/editors", None),
            {"model_text": "old model", "data_text": "old data"},
        )
        result = OPLIDE._handle_ide_bridge_request(dummy, "PUT", "/editors", {"data_text": "new data"})

        self.assertEqual(result["updated"], ["data_text"])
        self.assertEqual(model.value, "old model")
        self.assertEqual(data.value, "new data")
        dummy._resolve_editor_replacement.assert_called_once_with("Update from MCP", model=False, data=True, cancelled=None)
        dummy._on_text_change.assert_called_once_with(data, True)
        self.assertEqual(dummy.status_var.get(), "Updated from MCP")

        with self.assertRaisesRegex(ValueError, "must be a string"):
            OPLIDE._handle_ide_bridge_request(dummy, "PUT", "/editors", {"model_text": 1})

        with self.assertRaisesRegex(ValueError, "data_text must be a string"):
            OPLIDE._handle_ide_bridge_request(dummy, "PUT", "/editors", {"data_text": None})
        with self.assertRaisesRegex(ValueError, "data_text must be a string"):
            OPLIDE._handle_ide_bridge_request(dummy, "PUT", "/editors", {"model_text": "new model", "data_text": None})
        self.assertEqual(model.value, "old model")
        self.assertEqual(data.value, "new data")

    def test_queue_text_writer_buffers_lines_and_ignores_queue_errors(self):
        """Solver-process text is forwarded line-by-line and queue failures are non-fatal."""

        class DummyQueue:
            def __init__(self):
                self.items = []

            def put(self, item):
                self.items.append(item)

        q = DummyQueue()
        writer = _QueueTextWriter(q)

        self.assertEqual(writer.write("alpha"), 5)
        self.assertEqual(q.items, [])
        writer.write(" beta\nnext")
        self.assertEqual(q.items, [("log", "alpha beta\n")])
        writer.flush()
        self.assertEqual(q.items[-1], ("log", "next"))

        writer._queue = SimpleNamespace(put=mock.Mock(side_effect=RuntimeError("closed")))
        writer.write("lost\n")
        writer.flush()

    def test_fd_log_redirector_restore_and_read_pipe_error_paths(self):
        """File-descriptor log redirection restores saved descriptors and tolerates read failures."""
        writer = SimpleNamespace(flush=mock.Mock(), write=mock.Mock())
        redirector = _FdLogRedirector(writer)

        redirector._restore_fds()
        self.assertFalse(redirector._active)

        with (
            mock.patch.object(pyopl_ide_bootstrap.os, "dup2") as dup2_mock,
            mock.patch.object(pyopl_ide_bootstrap.os, "close") as close_mock,
        ):
            redirector._saved_fds = {1: 10, 2: 11}
            redirector._active = True
            redirector._restore_fds()

        self.assertEqual(dup2_mock.call_count, 2)
        self.assertEqual(close_mock.call_count, 2)
        self.assertFalse(redirector._active)

        redirector._pipe_read = 3
        with mock.patch.object(pyopl_ide_bootstrap.select, "select", side_effect=RuntimeError("select failed")):
            redirector._read_pipe()
        writer.write.assert_not_called()

    def test_find_and_toggle_run_menu_entry(self):
        """The Run menu item is found by label and toggled between solve and stop states."""

        class Menu:
            def __init__(self):
                self.labels = ["Open", "Solve", "Other"]
                self.configured = []

            def index(self, value):
                return len(self.labels) - 1 if value == "end" else None

            def entrycget(self, index, option):
                if index == 0:
                    raise RuntimeError("skip")
                return self.labels[index]

            def entryconfigure(self, index, **kwargs):
                self.configured.append((index, kwargs))
                if "label" in kwargs:
                    self.labels[index] = kwargs["label"]

        dummy = SimpleNamespace(run_menu=Menu(), stop_model=mock.Mock(), run_model=mock.Mock())
        dummy._find_run_stop_menu_index = lambda: OPLIDE._find_run_stop_menu_index(dummy)
        dummy._accel = lambda key: f"Cmd+{key}"

        self.assertEqual(OPLIDE._find_run_stop_menu_index(dummy), 1)
        OPLIDE._set_run_menu_running(dummy, True)
        self.assertEqual(dummy.run_menu.labels[1], "Stop")
        self.assertEqual(dummy.run_menu.configured[-1][1]["accelerator"], "")
        OPLIDE._set_run_menu_running(dummy, False)
        self.assertEqual(dummy.run_menu.labels[1], "Solve")
        self.assertEqual(dummy.run_menu.configured[-1][1]["accelerator"], "Cmd+R")

        self.assertIsNone(OPLIDE._find_run_stop_menu_index(SimpleNamespace()))

    def test_foreground_operation_lifecycle_and_editor_locking(self):
        """Foreground operations create an output session, lock editors, and block competing actions."""

        class Widget:
            def __init__(self):
                self.state = "normal"

            def cget(self, key):
                return self.state

            def config(self, **kwargs):
                self.state = kwargs["state"]

        dummy = SimpleNamespace(
            _active_operation=None,
            status_var=DummyVar(),
            model_text=Widget(),
            data_text=Widget(),
            _clear_output=mock.Mock(return_value="session-1"),
            _refresh_foreground_operation_ui=mock.Mock(),
        )
        dummy._ensure_no_active_operation = lambda label: OPLIDE._ensure_no_active_operation(dummy, label)

        operation = OPLIDE._start_foreground_operation(
            dummy,
            kind="solve",
            label="Solve Model",
            header="Header",
            status="Running",
            solver_choice="highs",
        )

        self.assertIsInstance(operation, _ForegroundOperation)
        self.assertEqual(dummy.status_var.value, "Running")
        self.assertIs(dummy._active_operation, operation)
        dummy._refresh_foreground_operation_ui.assert_called_once()

        OPLIDE._set_editors_locked(dummy, True)
        self.assertEqual(dummy.model_text.state, "disabled")
        self.assertEqual(dummy.data_text.state, "disabled")
        OPLIDE._set_editors_locked(dummy, False)
        self.assertEqual(dummy.model_text.state, "normal")

        with mock.patch.object(pyopl_ide_bootstrap.messagebox, "showinfo"):
            blocked = OPLIDE._ensure_no_active_operation(dummy, "Export")
        self.assertFalse(blocked)
        self.assertIn("already running", dummy.status_var.value)
        OPLIDE._finish_foreground_operation(dummy, operation)
        self.assertIsNone(dummy._active_operation)

    def test_selected_output_session_text_and_prompt_append(self):
        """GenAI prompt helpers use the selected output session and preserve attachment payloads."""

        class Listbox:
            def __init__(self, selection):
                self.selection = selection

            def curselection(self):
                return self.selection

        dummy = SimpleNamespace(
            request_listbox=Listbox((1,)),
            _session_state=pyopl_ide_bootstrap._OutputSessionState(
                ids=["s1", "s2"], sessions={"s1": "first\n", "s2": "second\n"}, current_id="s1"
            ),
        )

        self.assertEqual(OPLIDE._get_selected_output_session_text(dummy), "second")
        dummy.request_listbox = Listbox(())
        dummy._session_state.viewing_id = "s1"
        self.assertEqual(OPLIDE._get_selected_output_session_text(dummy), "first")

        self.assertEqual(
            OPLIDE._append_output_to_prompt_input(dummy, "prompt", "out"), "prompt\n\n<session_output>\nout\n</session_output>"
        )
        merged = OPLIDE._append_output_to_prompt_input(dummy, {"text": "prompt", "images": [1]}, "out")
        self.assertEqual(merged["images"], [1])
        self.assertIn("<session_output>", merged["text"])
        self.assertEqual(OPLIDE._append_output_to_prompt_input(dummy, "prompt", ""), "prompt")

    def test_session_restore_no_artifacts_and_success(self):
        """Session model restore handles missing artifacts and restores saved model/data snapshots."""
        dummy = SimpleNamespace(
            _get_selected_request_session_id=mock.Mock(return_value="s1"),
            _get_output_session_artifacts=mock.Mock(return_value={}),
        )
        with mock.patch.object(pyopl_ide_bootstrap.messagebox, "showinfo") as showinfo:
            OPLIDE._show_session_model_preview(dummy)
            OPLIDE._show_session_model_diff(dummy)
            OPLIDE._restore_session_model(dummy)
        self.assertEqual(showinfo.call_count, 3)

        model = DummyText()
        data = DummyText()
        dummy = SimpleNamespace(
            _get_selected_request_session_id=mock.Mock(return_value="s1"),
            _get_output_session_artifacts=mock.Mock(return_value={"model_text": "m", "data_text": "d"}),
            model_text=model,
            data_text=data,
            _model_editor_state=pyopl_ide_bootstrap._EditorBufferState(path="old.mod"),
            _data_editor_state=pyopl_ide_bootstrap._EditorBufferState(path="old.dat"),
            editor_notebook=SimpleNamespace(tab=mock.Mock()),
            model_frame=object(),
            data_frame=object(),
            highlight=mock.Mock(),
            status_var=DummyVar(),
            _resolve_editor_replacement=mock.Mock(return_value=True),
        )
        with mock.patch.object(pyopl_ide_bootstrap.messagebox, "askyesno", return_value=True):
            OPLIDE._restore_session_model(dummy)

        self.assertEqual(model.value, "m")
        self.assertEqual(data.value, "d")
        self.assertIsNone(dummy._model_editor_state.path)
        self.assertIsNone(dummy._data_editor_state.path)
        self.assertEqual(dummy.status_var.value, "Model restored from session")
        self.assertEqual(dummy.highlight.call_count, 2)
        dummy._resolve_editor_replacement.assert_called_once_with("Restore Model", model=True, data=True)

    def test_new_model_cancellation_preserves_editor_buffers(self):
        dummy = SimpleNamespace(
            _ensure_no_active_operation=lambda _label: True,
            _resolve_editor_replacement=mock.Mock(return_value=False),
            model_text=mock.Mock(),
            data_text=mock.Mock(),
        )
        OPLIDE.new_model(dummy)
        dummy._resolve_editor_replacement.assert_called_once_with("New Model", model=True, data=True)
        dummy.model_text.delete.assert_not_called()
        dummy.data_text.delete.assert_not_called()

    def test_new_session_cancellation_preserves_history(self):
        dummy = SimpleNamespace(
            _ensure_no_active_operation=lambda _label: True,
            _resolve_editor_replacement=mock.Mock(return_value=False),
            _reset_editors_for_new_session=mock.Mock(),
            _clear_output_session_state=mock.Mock(),
        )
        with mock.patch.object(pyopl_ide_bootstrap.messagebox, "askyesno", return_value=True):
            OPLIDE.new_session(dummy)
        dummy._resolve_editor_replacement.assert_called_once_with("New Session", model=True, data=True)
        dummy._reset_editors_for_new_session.assert_not_called()
        dummy._clear_output_session_state.assert_not_called()

    def test_open_model_cancellation_preserves_editor_and_data_path(self):
        dummy = SimpleNamespace(
            _resolve_editor_replacement=mock.Mock(return_value=False),
            model_text=mock.Mock(),
            data_text=mock.Mock(),
            _store_fold_state=mock.Mock(),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "new.mod"
            model_path.write_text("new model", encoding="utf-8")
            self.assertFalse(OPLIDE._open_model_path(dummy, str(model_path)))
        dummy._resolve_editor_replacement.assert_called_once_with("Open Model", model=True, data=False)
        dummy.model_text.delete.assert_not_called()
        dummy.data_text.delete.assert_not_called()

    def test_mcp_cancelled_update_reports_error_without_mutating_editor(self):
        model = DummyText("edited model")
        dummy = SimpleNamespace(
            model_text=model,
            data_text=DummyText("data"),
            _get_editor_text=lambda widget: widget.get(),
            _resolve_editor_replacement=mock.Mock(return_value=False),
            status_var=DummyVar(),
        )
        with self.assertRaisesRegex(ValueError, "cancelled"):
            OPLIDE._handle_ide_bridge_request(dummy, "PUT", "/editors", {"model_text": "replacement"})
        self.assertEqual(model.value, "edited model")

    def test_mcp_timeout_after_dialog_prevents_editor_update(self):
        cancelled = pyopl_ide_bootstrap.threading.Event()
        model = DummyText("edited model")

        def time_out(*_args, **_kwargs):
            cancelled.set()
            return True

        dummy = SimpleNamespace(
            model_text=model,
            data_text=DummyText("data"),
            _get_editor_text=lambda widget: widget.get(),
            _resolve_editor_replacement=mock.Mock(side_effect=time_out),
        )
        with self.assertRaisesRegex(ValueError, "timeout"):
            OPLIDE._handle_ide_bridge_request(dummy, "PUT", "/editors", {"model_text": "replacement"}, cancelled)
        self.assertEqual(model.value, "edited model")

    def test_load_session_restores_content_addressed_artifacts_files_and_tabs(self):
        """Session loading restores output history, snapshot stores, editor files, and tab labels."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.mod"
            data_path = Path(tmpdir) / "data.dat"
            session_path = Path(tmpdir) / ".pyopl_session"
            model_path.write_text("model text", encoding="utf-8")
            data_path.write_text("data text", encoding="utf-8")
            session_path.write_text(
                pyopl_ide_bootstrap.json.dumps(
                    {
                        "output_sessions": {"s1": "output"},
                        "output_session_ids": ["s1"],
                        "output_session_display": {"s1": "2026-01-01 10:00:00 • Solve"},
                        "model_snapshots": {"sha256:model": "saved model"},
                        "data_snapshots": {"sha256:data": "saved data"},
                        "output_session_artifacts": {
                            "s1": {"model_hash": "sha256:model", "data_hash": "sha256:data"},
                            "bad": "skip",
                        },
                        "current_output_session_id": "s1",
                        "viewing_output_session_id": "s1",
                        "model_file": str(model_path),
                        "data_file": str(data_path),
                    }
                ),
                encoding="utf-8",
            )

            class Listbox:
                def __init__(self):
                    self.items = []
                    self.selected = None
                    self.active = None

                def delete(self, *_args):
                    self.items.clear()

                def insert(self, _index, value):
                    self.items.append(value)

                def selection_clear(self, *_args):
                    self.selected = None

                def selection_set(self, index):
                    self.selected = index

                def activate(self, index):
                    self.active = index

            class Notebook:
                def __init__(self):
                    self.tabs = []

                def tab(self, frame, **kwargs):
                    self.tabs.append((frame, kwargs))

            output_text = ExistingDummyText()
            model_text = DummyText()
            data_text = DummyText()
            listbox = Listbox()
            notebook = Notebook()
            dummy = OPLIDE.__new__(OPLIDE)
            dummy.tk = SimpleNamespace()
            dummy._session_state = pyopl_ide_bootstrap._OutputSessionState()
            dummy._model_editor_state = pyopl_ide_bootstrap._EditorBufferState()
            dummy._data_editor_state = pyopl_ide_bootstrap._EditorBufferState()
            dummy._session_file_path = lambda: str(session_path)
            dummy.request_listbox = listbox
            dummy.output_text = output_text
            dummy._model_editor_state.path = None
            dummy._data_editor_state.path = None
            dummy.model_text = model_text
            dummy.data_text = data_text
            dummy.editor_notebook = notebook
            dummy.model_frame = "model-frame"
            dummy.data_frame = "data-frame"

            OPLIDE._load_session(dummy)

        self.assertEqual(dummy._session_state.sessions, {"s1": "output"})
        self.assertEqual(dummy._session_state.timestamps["s1"], "2026-01-01 10:00:00")
        self.assertEqual(dummy._session_state.labels["s1"], "Solve")
        self.assertEqual(
            dummy._session_state.artifacts,
            {"s1": {"model_hash": "sha256:model", "data_hash": "sha256:data"}},
        )
        self.assertEqual(
            OPLIDE._get_output_session_artifacts(dummy, "s1"), {"model_text": "saved model", "data_text": "saved data"}
        )
        self.assertEqual(listbox.items, ["2026-01-01 10:00:00 • Solve"])
        self.assertEqual(listbox.selected, 0)
        self.assertEqual(output_text.value, "output")
        self.assertEqual(model_text.value, "model text")
        self.assertEqual(data_text.value, "data text")
        self.assertEqual(
            notebook.tabs[-2:], [("model-frame", {"text": "Model: model.mod"}), ("data-frame", {"text": "Data: data.dat"})]
        )

    def test_populate_diff_preview_text_tags_headers_and_changes(self):
        """Diff preview rendering writes headers and tags additions/removals/context."""
        text = ExistingDummyText()
        dummy = SimpleNamespace(theme_var=DummyVar("bootstrap-light"))
        dummy._configure_diff_preview_tags = lambda text_widget: OPLIDE._configure_diff_preview_tags(dummy, text_widget)

        OPLIDE._populate_diff_preview_text(dummy, text, "same\nold\n", "same\nnew\n")

        self.assertIn("--- Historical", text.value)
        self.assertIn("+++ Current", text.value)
        self.assertIn("- old", text.value)
        self.assertIn("+ new", text.value)
        self.assertIn({"state": "normal"}, text.config_calls)
        self.assertEqual(text.config_calls[-1], {"state": "disabled"})
        configured_tags = {args[0] for args, _kwargs in text.tags}
        self.assertTrue({"diff_header", "diff_add", "diff_remove", "diff_context"}.issubset(configured_tags))

    def test_expose_selected_diff_preview_invalidates_selected_text(self):
        selected = mock.Mock()
        selected.winfo_exists.return_value = True
        notebook = SimpleNamespace(select=mock.Mock(return_value="data-frame"))

        OPLIDE._expose_selected_diff_preview(notebook, {"model-frame": mock.Mock(), "data-frame": selected})

        selected.event_generate.assert_called_once_with("<Expose>", when="tail")

    def test_append_solver_log_text_and_stop_timer_cover_red_paths(self):
        """Solver log append and run-timer stop handle visible widgets and cancellation."""
        log_text = ExistingDummyText()
        dummy = SimpleNamespace(_solver_log_text=log_text)

        OPLIDE._append_solver_log_text(dummy, "solver line")

        self.assertEqual(log_text.value, "solver line")
        self.assertTrue(log_text.seen)
        self.assertEqual(log_text.config_calls[0], {"state": "normal"})
        self.assertEqual(log_text.config_calls[-1], {"state": "disabled"})

        status_runtime_var = DummyVar("old")
        dummy = SimpleNamespace(
            _run_timer_after_id="after-id",
            _run_started_at=123.0,
            after_cancel=mock.Mock(),
            status_runtime_var=status_runtime_var,
        )
        OPLIDE._stop_run_timer(dummy)
        dummy.after_cancel.assert_called_once_with("after-id")
        self.assertIsNone(dummy._run_timer_after_id)
        self.assertIsNone(dummy._run_started_at)
        self.assertEqual(status_runtime_var.value, "")

    def test_save_as_helpers_write_files_and_update_session(self):
        """Save-as helpers write editor contents, update baselines, tab labels, and save session."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "saved.mod"
            data_path = Path(tmpdir) / "saved.dat"

            class Notebook:
                def __init__(self):
                    self.calls = []

                def tab(self, frame, **kwargs):
                    self.calls.append((frame, kwargs))

            notebook = Notebook()
            dummy = SimpleNamespace(
                _model_editor_state=pyopl_ide_bootstrap._EditorBufferState(),
                _data_editor_state=pyopl_ide_bootstrap._EditorBufferState(),
                model_text=DummyText("model body\n"),
                data_text=DummyText("data body\n"),
                editor_notebook=notebook,
                model_frame="model-frame",
                data_frame="data-frame",
                _get_editor_text=lambda widget: widget.get(),
                _save_session=mock.Mock(),
            )

            with mock.patch.object(pyopl_ide_bootstrap.filedialog, "asksaveasfilename", return_value=str(model_path)):
                OPLIDE.save_model_as(dummy)
            with mock.patch.object(pyopl_ide_bootstrap.filedialog, "asksaveasfilename", return_value=str(data_path)):
                OPLIDE.save_data_as(dummy)

            self.assertEqual(model_path.read_text(encoding="utf-8"), "model body\n")
            self.assertEqual(data_path.read_text(encoding="utf-8"), "data body\n")
            self.assertEqual(dummy._model_editor_state.saved_text, "model body\n")
            self.assertEqual(dummy._data_editor_state.saved_text, "data body\n")
            self.assertEqual(
                notebook.calls[-2:],
                [("model-frame", {"text": "Model: saved.mod"}), ("data-frame", {"text": "Data: saved.dat"})],
            )
            self.assertEqual(dummy._save_session.call_count, 2)

    def test_save_as_failure_keeps_original_paths_and_dirty_baselines(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for kind, save_as in (("model", OPLIDE.save_model_as), ("data", OPLIDE.save_data_as)):
                with self.subTest(kind=kind):
                    extension = ".mod" if kind == "model" else ".dat"
                    original = Path(tmpdir) / f"original{extension}"
                    destination = Path(tmpdir) / f"failed{extension}"
                    original.write_text("saved content", encoding="utf-8")
                    dummy = SimpleNamespace(
                        _model_editor_state=pyopl_ide_bootstrap._EditorBufferState(
                            path=str(original), saved_text="saved content"
                        ),
                        _data_editor_state=pyopl_ide_bootstrap._EditorBufferState(
                            path=str(original), saved_text="saved content"
                        ),
                        model_text=DummyText("edited content\n"),
                        data_text=DummyText("edited content\n"),
                        editor_notebook=mock.Mock(),
                        model_frame="model-frame",
                        data_frame="data-frame",
                        _get_editor_text=lambda widget: widget.get(),
                        _save_session=mock.Mock(),
                    )
                    with (
                        mock.patch.object(pyopl_ide_bootstrap.filedialog, "asksaveasfilename", return_value=str(destination)),
                        mock.patch.object(pyopl_ide_bootstrap, "open", side_effect=OSError("disk full"), create=True),
                        mock.patch.object(pyopl_ide_bootstrap.messagebox, "showerror") as showerror,
                    ):
                        save_as(dummy)
                    editor = getattr(dummy, f"_{kind}_editor_state")
                    self.assertEqual(editor.path, str(original))
                    self.assertEqual(editor.saved_text, "saved content")
                    self.assertEqual(original.read_text(encoding="utf-8"), "saved content")
                    self.assertFalse(destination.exists())
                    dummy._save_session.assert_not_called()
                    showerror.assert_called_once()

    def test_regular_data_save_preserves_trailing_newlines(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "data.dat"
            dummy = SimpleNamespace(
                _data_editor_state=pyopl_ide_bootstrap._EditorBufferState(path=str(path)),
                data_text=DummyText("data body\n\n"),
                editor_notebook=mock.Mock(),
                data_frame="data-frame",
                _get_editor_text=lambda widget: widget.get(),
                _save_session=mock.Mock(),
            )
            OPLIDE.save_data(dummy)
            self.assertEqual(path.read_text(encoding="utf-8"), "data body\n\n")
            self.assertEqual(dummy._data_editor_state.saved_text, "data body\n\n")

    def test_untitled_save_failure_does_not_assign_file_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for kind, save in (("model", OPLIDE.save_model), ("data", OPLIDE.save_data)):
                with self.subTest(kind=kind):
                    extension = ".mod" if kind == "model" else ".dat"
                    path = Path(tmpdir) / f"failed{extension}"
                    dummy = SimpleNamespace(
                        _model_editor_state=pyopl_ide_bootstrap._EditorBufferState(),
                        _data_editor_state=pyopl_ide_bootstrap._EditorBufferState(),
                        model_text=DummyText("edited"),
                        data_text=DummyText("edited"),
                        editor_notebook=mock.Mock(),
                        model_frame="model-frame",
                        data_frame="data-frame",
                        _get_editor_text=lambda widget: widget.get(),
                        _save_session=mock.Mock(),
                    )
                    with (
                        mock.patch.object(pyopl_ide_bootstrap.filedialog, "asksaveasfilename", return_value=str(path)),
                        mock.patch.object(pyopl_ide_bootstrap, "open", side_effect=OSError("disk full"), create=True),
                        mock.patch.object(pyopl_ide_bootstrap.messagebox, "showerror") as showerror,
                        self.assertLogs(pyopl_ide_bootstrap.__name__, level="ERROR"),
                    ):
                        save(dummy)
                    self.assertIsNone(getattr(dummy, f"_{kind}_editor_state").path)
                    self.assertFalse(path.exists())
                    dummy._save_session.assert_not_called()
                    showerror.assert_called_once()

    def test_copy_exemplar_to_tmp_uses_exemplar_name_and_unique_timestamped_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            exemplar_dir = root / "exemplar"
            exemplar_dir.mkdir()
            exemplar_model = exemplar_dir / "exemplar.mod"
            exemplar_data = exemplar_dir / "exemplar.dat"
            exemplar_model.write_text("original model", encoding="utf-8")
            exemplar_data.write_text("original data", encoding="utf-8")
            existing_copy = root / "tmp" / "fleet_2026-08-25_12-34-56.mod"
            existing_copy.parent.mkdir()
            existing_copy.write_text("existing", encoding="utf-8")

            with (
                mock.patch.object(pyopl_ide_bootstrap.Path, "cwd", return_value=root),
                mock.patch.object(pyopl_ide_bootstrap, "datetime") as mocked_datetime,
            ):
                mocked_datetime.now.return_value.strftime.return_value = "2026-08-25_12-34-56"
                model_path, data_path = OPLIDE._copy_exemplar_to_tmp(exemplar_model, exemplar_data, "fleet")

            cloned_model = Path(model_path)
            cloned_data = Path(data_path)
            self.assertEqual(cloned_model.name, "fleet_2026-08-25_12-34-56_1.mod")
            self.assertEqual(cloned_data.name, "fleet_2026-08-25_12-34-56_1.dat")
            self.assertEqual(exemplar_model.read_text(encoding="utf-8"), "original model")
            self.assertEqual(exemplar_data.read_text(encoding="utf-8"), "original data")
            self.assertEqual(cloned_model.read_text(encoding="utf-8"), "original model")
            self.assertEqual(cloned_data.read_text(encoding="utf-8"), "original data")

    def test_copy_exemplar_to_tmp_removes_only_its_partial_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source_model = root / "source.mod"
            source_data = root / "source.dat"
            source_model.write_text("model", encoding="utf-8")
            source_data.write_text("data", encoding="utf-8")
            copy = pyopl_ide_bootstrap.shutil.copyfileobj

            def fail_on_data(source, target):
                copy(source, target)
                if target.name.endswith(".dat"):
                    raise OSError("copy failed")

            with (
                mock.patch.object(Path, "cwd", return_value=root),
                mock.patch.object(pyopl_ide_bootstrap.shutil, "copyfileobj", side_effect=fail_on_data),
            ):
                with self.assertRaisesRegex(OSError, "copy failed"):
                    OPLIDE._copy_exemplar_to_tmp(source_model, source_data, "fleet")

            self.assertEqual(list((root / "tmp").iterdir()), [])
            self.assertEqual(source_model.read_text(encoding="utf-8"), "model")
            self.assertEqual(source_data.read_text(encoding="utf-8"), "data")

    def test_copy_remote_exemplar_bytes_to_tmp(self):
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(Path, "cwd", return_value=Path(tmpdir)):
            model_path, data_path = OPLIDE._copy_exemplar_to_tmp(b"remote model", b"remote data", "fleet")
            self.assertEqual(Path(model_path).read_bytes(), b"remote model")
            self.assertEqual(Path(data_path).read_bytes(), b"remote data")

    def test_copy_exemplar_to_tmp_does_not_overwrite_existing_destination(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source_model = root / "source.mod"
            source_data = root / "source.dat"
            source_model.write_text("new model", encoding="utf-8")
            source_data.write_text("new data", encoding="utf-8")
            existing_model = root / "tmp" / "fleet.mod"
            existing_model.parent.mkdir()
            existing_model.write_text("existing model", encoding="utf-8")
            target_data = root / "tmp" / "fleet.dat"

            with (
                mock.patch.object(Path, "cwd", return_value=root),
                mock.patch.object(
                    OPLIDE,
                    "_unique_timestamped_model_data_paths",
                    return_value=(existing_model, target_data),
                ),
            ):
                with self.assertRaises(FileExistsError):
                    OPLIDE._copy_exemplar_to_tmp(source_model, source_data, "fleet")

            self.assertEqual(existing_model.read_text(encoding="utf-8"), "existing model")
            self.assertFalse(target_data.exists())

    def test_poll_solver_empty_queue_handles_running_and_unexpected_exit(self):
        """Polling reschedules live solvers and reports dead solvers with no terminal message."""

        class EmptyQueue:
            def get_nowait(self):
                raise pyopl_ide_bootstrap.queue.Empty

            def close(self):
                pass

            def cancel_join_thread(self):
                pass

        class Process:
            def __init__(self, alive):
                self.alive = alive

            def is_alive(self):
                return self.alive

        operation = pyopl_ide_bootstrap._ForegroundOperation("solve", "Solve", "s1")
        running = SimpleNamespace(
            _solver_ipc=pyopl_ide_bootstrap._SolverProcessState(Process(True), EmptyQueue()),
            after=mock.Mock(),
            _poll_solver=mock.Mock(),
        )
        OPLIDE._poll_solver(running, operation)
        running.after.assert_called_once()

        dead = SimpleNamespace(
            _solver_ipc=pyopl_ide_bootstrap._SolverProcessState(Process(False), EmptyQueue()),
            _set_run_menu_running=mock.Mock(),
            _restore_output_textbox=mock.Mock(),
            _append_output=mock.Mock(),
            _stop_run_timer=mock.Mock(),
            status_var=DummyVar(),
            _finish_solver_progress=mock.Mock(),
            _finish_foreground_operation=mock.Mock(),
        )
        dead._cleanup_solver_ipc = lambda cancel_queue_thread: OPLIDE._cleanup_solver_ipc(
            dead, cancel_queue_thread=cancel_queue_thread
        )

        OPLIDE._poll_solver(dead, operation)

        dead._append_output.assert_called_once_with("\nError: Solver process terminated unexpectedly.\n", "s1")
        self.assertEqual(dead.status_var.value, "Error: Solver process terminated.")
        dead._finish_solver_progress.assert_called_once_with(status="ended unexpectedly")
        dead._finish_foreground_operation.assert_called_once_with(operation)

    def test_poll_solver_routes_progress_filters_non_dict_and_handles_error(self):
        """Polling consumes progress/log messages and handles non-success terminal messages."""

        class Process:
            def is_alive(self):
                return False

            def join(self, timeout=None):
                pass

        class Queue:
            def __init__(self):
                self.items = [("progress", {"runtime": 1}), ("progress", "ignore"), ("log", "hello"), ("error", "boom")]

            def get_nowait(self):
                if self.items:
                    return self.items.pop(0)
                raise pyopl_ide_bootstrap.queue.Empty

            def close(self):
                pass

            def join_thread(self):
                pass

        operation = pyopl_ide_bootstrap._ForegroundOperation("solve", "Solve", "s1")
        dummy = SimpleNamespace(
            _solver_ipc=pyopl_ide_bootstrap._SolverProcessState(Process(), Queue()),
            _record_solver_progress=mock.Mock(),
            _append_solver_log_text=mock.Mock(),
            _set_run_menu_running=mock.Mock(),
            _stop_run_timer=mock.Mock(),
            _restore_output_textbox=mock.Mock(),
            _finish_solver_progress=mock.Mock(),
            _append_output=mock.Mock(),
            status_var=DummyVar(),
            _finish_foreground_operation=mock.Mock(),
        )
        dummy._cleanup_solver_ipc = lambda cancel_queue_thread: OPLIDE._cleanup_solver_ipc(
            dummy, cancel_queue_thread=cancel_queue_thread
        )

        with self.assertLogs(pyopl_ide_bootstrap.__name__, level="WARNING") as logged:
            OPLIDE._poll_solver(dummy, operation)

        dummy._record_solver_progress.assert_called_once_with({"runtime": 1})
        self.assertIn("non-dictionary payload", logged.output[0])
        dummy._append_solver_log_text.assert_called_once_with("hello")
        dummy._finish_solver_progress.assert_called_once_with(status="failed")
        dummy._append_output.assert_called_once_with("\nError:\nboom\n", "s1")
        self.assertEqual(dummy.status_var.value, "Error running model")
        dummy._finish_foreground_operation.assert_called_once_with(operation)

    def test_terminal_result_stops_worker_still_flushing_logs(self):
        worker = mock.Mock()
        worker.process.is_alive.return_value = True
        dummy = SimpleNamespace(
            _solver_ipc=worker,
            _cleanup_solver_ipc=mock.Mock(),
            _set_run_menu_running=mock.Mock(),
            _stop_run_timer=mock.Mock(),
            _restore_output_textbox=mock.Mock(),
            _finish_solver_progress=mock.Mock(),
            _display_solve_results=mock.Mock(),
            _finish_foreground_operation=mock.Mock(),
        )

        OPLIDE._finalize_solver_poll(dummy, "success", {"status": "OPTIMAL"}, None)

        worker.stop.assert_called_once_with()
        worker.cleanup.assert_called_once_with(cancel_queue_thread=False)
        dummy._display_solve_results.assert_called_once()

        worker.reset_mock()
        worker.process.is_alive.return_value = False
        OPLIDE._finalize_solver_poll(dummy, "success", {"status": "OPTIMAL"}, None)
        worker.stop.assert_not_called()

    def test_poll_solver_solve_and_explain_skips_failed_solution(self):
        """Solve-and-explain success path skips GenAI explanation when solver output is unsuccessful."""

        class Process:
            def is_alive(self):
                return False

            def join(self, timeout=None):
                pass

        class Queue:
            def __init__(self):
                self.items = [("success", {"status": "INFEASIBLE"})]

            def get_nowait(self):
                if self.items:
                    return self.items.pop(0)
                raise pyopl_ide_bootstrap.queue.Empty

            def close(self):
                pass

            def join_thread(self):
                pass

        operation = pyopl_ide_bootstrap._ForegroundOperation(
            "solve", "Solve", "s1", solver_choice="gurobi", explain_after_solve=True
        )
        dummy = SimpleNamespace(
            _solver_ipc=pyopl_ide_bootstrap._SolverProcessState(Process(), Queue()),
            _set_run_menu_running=mock.Mock(),
            _stop_run_timer=mock.Mock(),
            _restore_output_textbox=mock.Mock(),
            _finish_solver_progress=mock.Mock(),
            _display_solve_results=mock.Mock(),
            _append_output=mock.Mock(),
            _finish_foreground_operation=mock.Mock(),
        )
        dummy._cleanup_solver_ipc = lambda cancel_queue_thread: OPLIDE._cleanup_solver_ipc(
            dummy, cancel_queue_thread=cancel_queue_thread
        )

        OPLIDE._poll_solver(dummy, operation)

        dummy._display_solve_results.assert_called_once_with({"status": "INFEASIBLE"}, session_id="s1", solver_choice="gurobi")
        dummy._append_output.assert_called_once_with(
            "\n[GenAI] Skipping explanation because solve did not produce a successful solution.\n",
            "s1",
        )
        self.assertEqual(dummy._finish_foreground_operation.call_args_list, [mock.call(operation), mock.call(operation)])

    def test_poll_solver_solve_and_explain_success_starts_feedback_thread(self):
        """Successful solve-and-explain starts the asynchronous feedback worker and defers operation finish."""

        class Process:
            def is_alive(self):
                return False

            def join(self, timeout=None):
                pass

        class Queue:
            def __init__(self):
                self.items = [("success", {"status": "OPTIMAL", "solution": {"x": 1}})]

            def get_nowait(self):
                if self.items:
                    return self.items.pop(0)
                raise pyopl_ide_bootstrap.queue.Empty

            def close(self):
                pass

            def join_thread(self):
                pass

        started = []

        class ThreadFactory:
            def __init__(self, target, daemon):
                self.target = target
                self.daemon = daemon

            def start(self):
                started.append(self)

        operation = pyopl_ide_bootstrap._ForegroundOperation(
            "solve",
            "Solve",
            "s1",
            solver_choice="gurobi",
            model_file="m.mod",
            data_file="d.dat",
            explain_after_solve=True,
        )
        dummy = SimpleNamespace(
            _solver_ipc=pyopl_ide_bootstrap._SolverProcessState(Process(), Queue()),
            _set_run_menu_running=mock.Mock(),
            _stop_run_timer=mock.Mock(),
            _restore_output_textbox=mock.Mock(),
            _finish_solver_progress=mock.Mock(),
            _display_solve_results=mock.Mock(),
            _finish_foreground_operation=mock.Mock(),
            genai_provider="openai",
            genai_model="model",
        )
        dummy._cleanup_solver_ipc = lambda cancel_queue_thread: OPLIDE._cleanup_solver_ipc(
            dummy, cancel_queue_thread=cancel_queue_thread
        )

        with mock.patch.object(
            pyopl_ide_bootstrap.threading, "Thread", side_effect=lambda target, daemon: ThreadFactory(target, daemon)
        ):
            OPLIDE._poll_solver(dummy, operation)

        dummy._display_solve_results.assert_called_once()
        dummy._finish_foreground_operation.assert_not_called()
        self.assertEqual(len(started), 1)
        self.assertTrue(started[0].daemon)

    def test_solver_progress_recording_trimming_and_stats(self):
        """Solver progress samples compute gap, trim rolling history, and update status values."""
        dummy = SimpleNamespace(
            _solver_progress_pending_sample=None,
            _solver_progress_update_after_id=None,
            _solver_progress_samples=[{"runtime": i} for i in range(200)],
            _solver_progress_rolling_seconds=10,
            _solver_progress_stat_vars={
                "LB": DummyVar(),
                "UB": DummyVar(),
                "Gap": DummyVar(),
                "Nodes": DummyVar(),
                "Solutions": DummyVar(),
                "Runtime": DummyVar(),
            },
            _solver_progress_stats_frame=object(),
            interface_font_family="TkDefaultFont",
            after=mock.Mock(return_value="after-id"),
            _flush_solver_progress_update=lambda: OPLIDE._flush_solver_progress_update(dummy),
            _display_solver_progress_enabled=lambda: True,
            _solver_tracks_progress=lambda solver_choice=None: True,
            _update_solver_progress_stats=lambda sample: OPLIDE._update_solver_progress_stats(dummy, sample),
            _append_solver_progress_sample=lambda sample: OPLIDE._append_solver_progress_sample(dummy, sample),
            _trim_solver_progress_samples=lambda: OPLIDE._trim_solver_progress_samples(dummy),
            _progress_sample_time=lambda sample: OPLIDE._progress_sample_time(dummy, sample),
            _solver_progress_stats=lambda sample: OPLIDE._solver_progress_stats(dummy, sample),
            _format_progress_value=lambda value: OPLIDE._format_progress_value(dummy, value),
            _redraw_solver_progress_chart=mock.Mock(),
        )

        OPLIDE._record_solver_progress(dummy, {"lower_bound": 90, "upper_bound": 100, "runtime": 201})
        self.assertAlmostEqual(dummy._solver_progress_pending_sample["gap"], 0.1)
        self.assertEqual(dummy._solver_progress_update_after_id, "after-id")
        OPLIDE._flush_solver_progress_update(dummy)
        self.assertIsNone(dummy._solver_progress_pending_sample)
        self.assertLessEqual(len(dummy._solver_progress_samples), 180)
        self.assertEqual(dummy._solver_progress_stat_vars["Gap"].value, "10%")
        self.assertEqual(dummy._solver_progress_stat_vars["Runtime"].value, "201.00s")
        self.assertEqual(dummy._solver_progress_stat_vars["LB"].value, "90")

        self.assertEqual(OPLIDE._progress_sample_time(dummy, {"time": "2.5"}), 2.5)
        self.assertIsNone(OPLIDE._progress_sample_time(dummy, {"runtime": "nan"}))
        self.assertEqual(OPLIDE._format_progress_value(dummy, None), "-")
        self.assertEqual(OPLIDE._format_progress_value(dummy, 1_200_000), "1.2e+06")

    def test_highs_uses_solver_progress_chart(self):
        dummy = SimpleNamespace(_current_solver_choice="highs")
        self.assertTrue(OPLIDE._solver_tracks_progress(dummy))
        self.assertTrue(OPLIDE._solver_tracks_progress(dummy, "gurobi"))

    def test_redraw_solver_progress_chart_waiting_line_and_points(self):
        """Progress chart rendering covers the waiting state and LB/UB line drawing path."""

        class Canvas:
            def __init__(self):
                self.calls = []

            def winfo_exists(self):
                return True

            def winfo_width(self):
                return 300

            def winfo_height(self):
                return 220

            def delete(self, *args):
                self.calls.append(("delete", args))

            def create_line(self, *args, **kwargs):
                self.calls.append(("line", args, kwargs))

            def create_text(self, *args, **kwargs):
                self.calls.append(("text", args, kwargs))

            def create_oval(self, *args, **kwargs):
                self.calls.append(("oval", args, kwargs))

        canvas = Canvas()
        dummy = SimpleNamespace(
            _solver_progress_canvas=canvas,
            _solver_progress_rolling_seconds=60,
            _solver_progress_samples=[],
            theme_var=SimpleNamespace(get=lambda: "bootstrap-light"),
            _theme_palette=OPLIDE._theme_palette,
            _display_solver_progress_enabled=lambda: True,
            _solver_tracks_progress=lambda: True,
        )
        OPLIDE._redraw_solver_progress_chart(dummy)
        self.assertTrue(any(call[0] == "text" and "Waiting" in call[2].get("text", "") for call in canvas.calls))
        axes = [call for call in canvas.calls if call[0] == "line" and "width" not in call[2]]
        self.assertEqual(len(axes), 2)
        self.assertTrue(all(call[2]["fill"] == "#212529" for call in axes))

        canvas.calls.clear()
        dummy._solver_progress_samples = [{"lower_bound": 1, "upper_bound": 3}, {"lower_bound": 2, "upper_bound": 4}]
        OPLIDE._redraw_solver_progress_chart(dummy)
        lines = [call for call in canvas.calls if call[0] == "line"]
        self.assertTrue(any(call[2].get("width") == 2 for call in lines))
        self.assertEqual(len([call for call in lines if "width" not in call[2]]), 2)
        legend_labels = [call for call in canvas.calls if call[0] == "text" and call[2].get("text") in ("LB", "UB")]
        self.assertEqual([call[1][1] for call in legend_labels], [12, 12])
        self.assertEqual([call[1][1] for call in lines if call[2].get("width") == 2][-2:], [12, 12])

    def test_solver_progress_window_uses_borderless_theme_surface(self):
        window = mock.Mock()
        header = mock.Mock()
        stats = mock.Mock()
        canvas = mock.Mock()
        dummy = SimpleNamespace(
            theme_var=SimpleNamespace(get=lambda: "bootstrap-light"),
            interface_font_family="TkDefaultFont",
            _theme_palette=OPLIDE._theme_palette,
        )
        with (
            mock.patch.object(pyopl_ide_bootstrap.tk, "Toplevel", return_value=window),
            mock.patch.object(pyopl_ide_bootstrap.ttk, "Frame", side_effect=[header, stats]),
            mock.patch.object(pyopl_ide_bootstrap.tk, "StringVar", return_value=mock.Mock()),
            mock.patch.object(pyopl_ide_bootstrap.ttk, "Label", return_value=mock.Mock()),
            mock.patch.object(pyopl_ide_bootstrap.tk, "Canvas", return_value=canvas) as canvas_factory,
        ):
            OPLIDE._create_solver_progress_window(dummy)

        window.configure.assert_called_once_with(bg="#ffffff")
        self.assertEqual(
            canvas_factory.call_args.kwargs,
            {"height": 260, "highlightthickness": 0, "bd": 0, "bg": "#ffffff"},
        )

    def test_ensure_saved_unsaved_changes_and_close(self):
        """Close-time helpers save editor buffers, detect unsaved changes, and shut down cleanly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.mod"
            data_path = Path(tmpdir) / "data.dat"
            dummy = SimpleNamespace(
                model_text=DummyText("model\n"),
                data_text=DummyText("data\n"),
                _model_editor_state=pyopl_ide_bootstrap._EditorBufferState(),
                _data_editor_state=pyopl_ide_bootstrap._EditorBufferState(),
            )
            with mock.patch.object(pyopl_ide_bootstrap.os, "getcwd", return_value=tmpdir):
                result = OPLIDE._ensure_model_data_saved(dummy)

            self.assertTrue(Path(result[0]).read_text(encoding="utf-8"), "model")
            self.assertTrue(Path(result[1]).read_text(encoding="utf-8"), "data")

            dummy = SimpleNamespace(
                model_text=DummyText("model"),
                data_text=DummyText("data"),
                _model_editor_state=pyopl_ide_bootstrap._EditorBufferState(),
                _data_editor_state=pyopl_ide_bootstrap._EditorBufferState(),
            )
            result = OPLIDE._ensure_model_data_saved(dummy, str(model_path), str(data_path))
            self.assertEqual(result, (str(model_path), str(data_path)))

        dummy = SimpleNamespace(
            model_text=DummyText("new"),
            data_text=DummyText("same"),
            _model_editor_state=pyopl_ide_bootstrap._EditorBufferState(saved_text="old"),
            _data_editor_state=pyopl_ide_bootstrap._EditorBufferState(saved_text="same"),
        )
        dummy._get_editor_text = lambda widget: widget.get()
        self.assertTrue(OPLIDE._has_unsaved_editor_changes(dummy))

        dummy = SimpleNamespace(
            _has_unsaved_editor_changes=mock.Mock(return_value=False),
            _confirm_quit_with_unsaved_changes=mock.Mock(return_value=False),
            _model_editor_state=pyopl_ide_bootstrap._EditorBufferState(highlight_after_ids={"validate": "model-id"}),
            _data_editor_state=pyopl_ide_bootstrap._EditorBufferState(highlight_after_ids={"fast": "data-id"}),
            after_cancel=mock.Mock(),
            stop_model=mock.Mock(),
            _save_settings=mock.Mock(),
            _save_session=mock.Mock(),
            _genai_attachments=pyopl_ide_bootstrap._GenAIAttachments(),
            _exemplar_save_state=pyopl_ide_bootstrap._ExemplarSaveState(),
            destroy=mock.Mock(),
            quit=mock.Mock(),
        )
        OPLIDE._on_close(dummy)
        self.assertTrue(dummy._shutting_down)
        self.assertTrue(dummy._exemplar_save_state.closed)
        self.assertEqual(dummy.after_cancel.call_count, 2)
        self.assertEqual(dummy._model_editor_state.highlight_after_ids, {})
        self.assertEqual(dummy._data_editor_state.highlight_after_ids, {})
        dummy.stop_model.assert_called_once()
        dummy.destroy.assert_called_once()
        dummy.quit.assert_called_once()


class TestIDEWorkerAndMapping(unittest.TestCase):
    def test_indexed_mapping_generation_validates_response(self):
        mapping = json.dumps(
            {
                "schema": "pyopl.uniform_indexed_observable_mapping",
                "version": 1,
                "observables": [
                    {
                        "kind": "indexed",
                        "name": "x[{t}]",
                        "left": {"expression": "x[t]", "domains": [{"name": "t", "range": "1..N"}]},
                        "right": {"expression": "x[t]", "domains": [{"name": "t", "range": "1..N"}]},
                    }
                ],
                "parameter_contract": {"facts": [], "indexed_facts": []},
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            left = Path(directory) / "left.mod"
            right = Path(directory) / "right.mod"
            left.write_text("left model", encoding="utf-8")
            right.write_text("right model", encoding="utf-8")
            progress = mock.Mock()
            with mock.patch.object(
                pyopl_ide_bootstrap, "generative_indexed_observable_mapping", return_value=mapping
            ) as generate:
                result = pyopl_ide_bootstrap._generate_dialog_mapping_text(
                    str(left), str(right), "", "", "abstract", "test-model", "openai", progress
                )
            self.assertEqual(result, mapping)
            generate.assert_called_once_with(
                "left model", "right model", model_name="test-model", llm_provider="openai", progress=progress
            )
            with mock.patch.object(
                pyopl_ide_bootstrap, "generative_indexed_observable_mapping", return_value='{"schema": "wrong"}'
            ):
                with self.assertRaisesRegex(ValueError, "unsupported uniform indexed mapping schema"):
                    pyopl_ide_bootstrap._generate_dialog_mapping_text(
                        str(left), str(right), "", "", "abstract", "test-model", "openai", progress
                    )

    def test_grounded_mapping_generation_uses_data_and_validates_columns(self):
        left_model = "int n = ...; dvar float x[1..n]; minimize x[1]; subject to {}"
        right_model = "int n = ...; dvar float y[1..n]; minimize y[1]; subject to {}"
        mapping = [{"name": "first", "left": {"coefficients": {"x_1": 1}}, "right": {"coefficients": {"y_1": 1}}}]
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("left.mod", "right.mod", "left.dat", "right.dat")]
            for path, content in zip(paths, (left_model, right_model, "n = 1;", "n = 1;")):
                path.write_text(content, encoding="utf-8")
            progress = mock.Mock()
            mapping_text = json.dumps(mapping)
            with mock.patch.object(
                pyopl_ide_bootstrap, "generative_observable_mapping", return_value=mapping_text
            ) as generate:
                result = pyopl_ide_bootstrap._generate_dialog_mapping_text(
                    *(str(path) for path in paths), "abstract", "test-model", "openai", progress
                )
            self.assertEqual(result, mapping_text)
            generate.assert_called_once_with(
                left_model, right_model, "n = 1;", "n = 1;", model_name="test-model", llm_provider="openai", progress=progress
            )

            mapping[0]["left"]["coefficients"] = {"missing_left": 1}
            mapping[0]["right"]["coefficients"] = {"missing_right": 1}
            with mock.patch.object(pyopl_ide_bootstrap, "generative_observable_mapping", return_value=json.dumps(mapping)):
                with self.assertRaisesRegex(ValueError, r"left: missing_left; right: missing_right"):
                    pyopl_ide_bootstrap._generate_dialog_mapping_text(
                        *(str(path) for path in paths), "concrete", "test-model", "openai", progress
                    )

    def test_solver_worker_reports_failure_and_flushes_logs(self):
        logs = mock.Mock()
        terminal = mock.Mock()
        stop = mock.Mock()
        stop.is_set.return_value = True

        def fail_solve(*args, **kwargs):
            print("partial log", end="")
            self.assertTrue(kwargs["stop_requested"]())
            kwargs["progress_callback"]({"nodes": 3})
            raise ValueError("invalid model")

        with (
            mock.patch.object(pyopl_ide_bootstrap, "_FdLogRedirector", return_value=nullcontext()),
            mock.patch("pyopl.pyopl_core.solve", side_effect=fail_solve),
        ):
            pyopl_ide_bootstrap._solve_wrapper("model.mod", "data.dat", "highs", {"limit": 1}, logs, stop, terminal)

        self.assertEqual(logs.put.call_args_list, [mock.call(("progress", {"nodes": 3})), mock.call(("log", "partial log"))])
        kind, message = terminal.send.call_args.args[0]
        self.assertEqual(kind, "error")
        self.assertIn("invalid model", message)
        terminal.close.assert_called_once_with()


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
