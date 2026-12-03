"""Eight-class selector regression tests; no camera, GPU, or model checkpoints required."""

from contextlib import contextmanager
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Queue
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/fdpose_perception'))
from fdpose_perception import live_pose
from fdpose_perception.adapters.pipe_yolo import PipeYoloDetector
from fdpose_perception.pipe_catalog import load_catalog, load_pipe_mesh
from fdpose_perception.preview import _display, _read_selection, _set_selection
from fdpose_perception.tracking import PosePipeline


MODELS = ROOT.parent / '8-model-ply'
CLASSES = ROOT / 'weights/pipe_yolo/classes.txt'


class PipeSelectorTests(unittest.TestCase):
    def setUp(self):
        self.targets = load_catalog(CLASSES, MODELS)

    def test_all_eight_actual_solidworks_models_load_in_metres(self):
        self.assertEqual(len(self.targets), 8)
        self.assertEqual((self.targets[3].name, self.targets[3].mesh.name),
                         ('dn75*50mm-U004', 'dn75x50mm-U004.PLY'))
        for target in self.targets:
            with self.subTest(pipe=target.name):
                mesh = load_pipe_mesh(target)
                self.assertGreater(len(mesh.faces), 1000)
                self.assertTrue(np.all((mesh.extents > 0.04) & (mesh.extents < 0.25)))
        np.testing.assert_allclose(load_pipe_mesh(self.targets[4]).extents,
                                   [0.1203, 0.1019, 0.1203], atol=0.0001)

    def test_bad_class_order_or_missing_ply_fails_early(self):
        with TemporaryDirectory() as tmp:
            names = Path(tmp) / 'classes.txt'
            names.write_text('\n'.join(reversed(CLASSES.read_text().splitlines())))
            with self.assertRaisesRegex(ValueError, 'class order'):
                load_catalog(names, MODELS)
            with self.assertRaisesRegex(ValueError, 'Missing PLY'):
                load_catalog(CLASSES, tmp)

    def test_same_engine_changes_class_and_discards_old_association(self):
        raw = np.zeros((1, 12, 8400), dtype=np.float32)
        for i in range(8):
            raw[0, :4, i] = [100 + i * 50, 280, 36, 45]
            raw[0, 4 + i, i] = 0.90 - i * 0.02
        session = Mock()
        session.names = [t.name for t in self.targets]
        session.get_inputs.return_value = [SimpleNamespace(name='rgb')]
        session.run.return_value = [raw]
        with patch('fdpose_perception.adapters.pipe_trt_session.TensorRTSession', return_value=session) as ctor:
            detector = PipeYoloDetector(Path('fake.engine'), 4)
            for target in self.targets:
                detector.set_reference_box([0, 0, 1, 1])
                detector.select_class(target.class_id)
                self.assertIsNone(detector.reference_box)
                self.assertEqual(detector.last_candidates, [])
                box, _, _ = detector.predict(np.zeros((640, 640, 3), dtype=np.uint8))
                self.assertAlmostEqual(float((box[0] + box[2]) / 2), 100 + 50 * target.class_id)
                self.assertEqual(detector.last_candidates[0]['class_name'], target.name)
            ctor.assert_called_once()

    def test_switch_during_registration_does_not_record_old_pose(self):
        pipeline = PosePipeline(Mock(), Mock(), None, None, None, Mock(),
                                init_width=640, est_refine_iter=3, mask_backend='sam2')
        recorder = Mock(tracked_poses=0)
        ui = SimpleNamespace(closed=lambda: True, interactive=True)
        pipeline.seek = Mock(return_value=object())  # Result from in-flight GPU work.
        pipeline.run(ui, recorder, 0, warmup_frames=0)
        recorder.write_pose.assert_not_called()
        recorder.close.assert_called_once()

    def test_bootstrap_switch_resets_estimator_without_reloading_weights(self):
        target = self.targets[3]
        engine = Mock()
        previous = SimpleNamespace(detector=SimpleNamespace(pipe_engine=engine),
                                   segmenter=object(), estimator=Mock(pose_last=object()))
        torch = SimpleNamespace(cuda=Mock())
        torch.cuda.is_available.return_value = True
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {'torch': torch}), patch.dict(os.environ):
            args = SimpleNamespace(output=Path(tmp) / 'new', class_id=3)
            switched = live_pose.bootstrap(args, ROOT, pipe_target=target, previous=previous)
        engine.select_class.assert_called_once_with(3)
        self.assertIs(switched.estimator, previous.estimator)
        self.assertIs(switched.segmenter, previous.segmenter)
        self.assertIs(switched.estimator.reset_object.call_args.kwargs['mesh'], switched.mesh)
        self.assertIsNone(switched.estimator.pose_last)
        self.assertIsNone(switched.session.confirmed_frame)

    def test_main_keeps_camera_open_and_separates_outputs_on_switch(self):
        current = [0, 4]
        camera = SimpleNamespace(metadata={'camera': 'mock'})
        opened = []

        @contextmanager
        def open_camera(*_):
            opened.append('open')
            yield camera
            opened.append('close')

        view = Mock(closed=False)
        view.selected.side_effect = lambda: tuple(current)
        estimator = object()
        calls = []

        def bootstrap(args, root, *, pipe_target, previous):
            self.assertEqual(args.mesh, pipe_target.mesh)
            self.assertIs(previous, estimator if calls else None)
            args.output.mkdir(parents=True)
            return estimator

        def run(args, model, transform, live_camera, *_args, selection=None):
            calls.append((args.class_name, live_camera, selection))
            self.assertTrue(args.geometry.is_file())
            np.testing.assert_array_equal(transform, np.eye(4))
            if len(calls) == 1:
                current[:] = [1, 3]

        with TemporaryDirectory() as tmp, patch.dict(os.environ):
            args = SimpleNamespace(pipe_targets=self.targets, camera='orbbec-ros', serial='mock',
                                   camera_namespace='/gemini', output=Path(tmp) / 'poses',
                                   show=True, class_id=4)
            with patch.object(live_pose, 'parse_args', return_value=args), \
                 patch.object(live_pose, 'make_preview', return_value=(view, view)), \
                 patch.object(live_pose, 'bootstrap', side_effect=bootstrap), \
                 patch.object(live_pose, 'run_pose_session', side_effect=run), \
                 patch('fdpose_perception.orbbec_ros.open_orbbec_ros', side_effect=open_camera):
                live_pose.main()
            events = [json.loads(line) for line in (args.output / 'target_switches.jsonl').read_text().splitlines()]
            self.assertEqual([e['class_id'] for e in events], [4, 3])
            self.assertEqual(len({e['output'] for e in events}), 2)
        self.assertEqual(opened, ['open', 'close'])
        self.assertEqual(calls, [('dn110mm-U031', camera, (0, 4)), ('dn75*50mm-U004', camera, (1, 3))])

    def test_reselection_roundtrip_gets_new_revision(self):
        selection = mp.get_context('spawn').Array('q', [0, 4])
        self.assertFalse(_set_selection(selection, 4))
        _set_selection(selection, 3)
        _set_selection(selection, 4)
        self.assertEqual(_read_selection(selection), (2, 4))

    @unittest.skipUnless(os.environ.get('DISPLAY'), 'Tk desktop not available')
    def test_tk_dropdown_changes_selection_and_drops_old_preview(self):
        import tkinter as tk
        from tkinter import ttk
        from threading import Event

        stop = Event()
        updates = Queue()
        ctx = mp.get_context('spawn')
        selection = ctx.Array('q', [0, 4])
        stats = ctx.Array('d', [0, 0])
        frame = np.zeros((40, 60, 3), dtype=np.uint8)
        actual_tk = tk.Tk
        try:
            root = actual_tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))

        def exercise_dropdown():
            controls = next(child for child in root.winfo_children() if isinstance(child, ttk.Frame))
            dropdown = next(child for child in controls.winfo_children() if isinstance(child, ttk.Combobox))
            dropdown.current(3)
            dropdown.event_generate('<<ComboboxSelected>>')
            updates.put(((0, 4), 'obsolete', frame))
            updates.put(((1, 3), 'correct', frame))

        root.after(5, exercise_dropdown)
        root.after(200, stop.set)
        with patch('tkinter.Tk', return_value=root):
            _display('mock', updates, stop, stats, selection, tuple(t.name for t in self.targets))
        self.assertEqual(_read_selection(selection), (1, 3))
        self.assertEqual(stats[0], 1)
