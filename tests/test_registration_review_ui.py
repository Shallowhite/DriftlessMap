"""Registration shortcuts and read-only views on a synthetic two-label atlas."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from tests.atlas_fixture import make_processed_atlas
from tests.test_v2_shell import V2_TEST_CHILD, isolated_gui_test


class RegistrationReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not V2_TEST_CHILD:
            return
        from PyQt6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        if not V2_TEST_CHILD:
            return
        from PyQt6.QtCore import QSettings
        from driftlessmap.v2.shell import V2Window

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.w = w = V2Window(QSettings(str(root / "prefs.ini"), QSettings.Format.IniFormat))
        self.e = e = w.engine
        self.addCleanup(self.close_window)
        folder = make_processed_atlas(root / "atlas", shape=(40, 40, 40))
        self.assertTrue(e.load_volume_atlas(str(folder)))
        cv2.imwrite(str(root / "section.png"), np.full((320, 240, 3), 120, dtype=np.uint8))
        self.assertTrue(e.add_section_from_file(str(root / "section.png")))
        e.atlas_view.cpage_ctrl.set_val(19)  # through both labels of the synthetic atlas
        w.go_to("register")
        w.set_view("compare")
        w.resize(1520, 920)
        w.show()
        w.activateWindow()
        if not e.tool_box.checkable_btn_dict["triang_btn"].isChecked():
            w.panels["register"].add_point.click()
        w.refresh()
        self.app.processEvents()

    def close_window(self):
        self.w.mark_saved()
        self.w.close()
        self.w.deleteLater()
        self.app.processEvents()

    def key(self, sequence):
        from PyQt6.QtTest import QTest
        from PyQt6.QtGui import QKeySequence

        self.w.refresh()
        self.e.image_view.img_stacks.setFocus()
        self.app.processEvents()
        QTest.keySequence(self.w, QKeySequence(sequence))
        self.app.processEvents()

    def pair(self, x, y):
        self.e._atlas_click_triang(None, x, y)
        self.e._image_click_triang(None, 10 * x, 10 * y)

    @isolated_gui_test
    def test_landmarks_undo_redo_by_keyboard(self):
        e = self.e
        original = e.current_registration_fingerprint()
        self.pair(6, 9)
        self.key("Ctrl+Z")
        self.assertEqual(e.histo_tri_inside_data, [])
        self.assertEqual(e.atlas_tri_inside_data, [[6, 9]])
        self.assertEqual(len(e.working_img_text), 0)
        self.key("Ctrl+Z")
        self.assertEqual(e.atlas_tri_inside_data, [])
        self.assertEqual(e.current_registration_fingerprint(), original)
        self.key("Ctrl+Shift+Z")
        self.key("Ctrl+Shift+Z")
        self.assertEqual(e.histo_tri_inside_data, [[60, 90]])
        self.assertEqual(len(e.working_img_text), 1)
        self.pair(17, 10)
        self.pair(14, 25)
        fp = e.current_registration_fingerprint()
        e._delete_paired_triangulation_landmark(1)
        self.key("Ctrl+Z")
        self.assertEqual(e.current_registration_fingerprint(), fp)
        self.assertEqual(e.working_img_text[1].toPlainText(), "2")
        self.key("Ctrl+Shift+Z")
        self.assertEqual(e.histo_tri_inside_data, [[60, 90], [140, 250]])
        self.key("Ctrl+Z")
        e._atlas_click_triang(None, 12, 20)
        self.assertEqual(e.next_redo(), (None, None))

    @isolated_gui_test
    def test_drag_is_one_step_and_guidance_never_edits_the_mesh(self):
        e, w = self.e, self.w
        for xy in ((5, 7), (19, 7), (5, 25), (19, 25), (12, 16)):
            self.pair(*xy)
        good = e.current_registration_fingerprint()
        w.refresh()
        self.assertTrue(w.ccf_lines.item.isVisible(), w.ccf_lines.status.text())
        self.assertEqual(w.mesh_guide.mode, "good")
        dots = e.image_view.img_stacks.image_dict["tri_pnts"]
        index = len(e.histo_tri_onside_data) + 4
        dots.dragPoint = object()
        dots.dragStarted.emit()
        for y, mode in ((143, "good"), (79, "danger"), (59, "fold")):
            dots.data["pos"][index] = (120, y)
            dots.mouseDragged.emit((None, index))
            w.refresh()
            self.assertEqual(w.mesh_guide.mode, mode)
            self.assertEqual(w.ccf_lines.item.isVisible(), mode != "fold")
        dots.dragPoint = None
        dots.dragFinished.emit()
        folded = e.current_registration_fingerprint()
        self.assertEqual(w.mesh_guide.numbers, (1, 2, 5))
        self.assertEqual(w.mesh_guide.hint.number, 5)
        self.assertEqual(e.histo_tri_inside_data[4], [120, 59])
        self.assertNotEqual(good, folded)
        self.key("Ctrl+Z")
        self.assertEqual(e.current_registration_fingerprint(), good)
        self.assertEqual(e.next_undo()[1], "Add section landmark")
        self.assertTrue(w.ccf_lines.item.isVisible())
        self.key("Ctrl+Shift+Z")
        self.assertEqual(e.current_registration_fingerprint(), folded)
        self.assertEqual(w.mesh_guide.mode, "fold")
        self.assertFalse(w.ccf_lines.item.isVisible())

    @isolated_gui_test
    def test_incomplete_pair_and_atlas_drag(self):
        e = self.e
        self.pair(6, 9)
        dots = e.atlas_view.working_atlas.image_dict["tri_pnts"]
        dots.dragStarted.emit()
        dots.data["pos"][-1] = (8, 7)
        dots.mouseDragged.emit((None, len(e.atlas_tri_data) - 1))
        dots.dragFinished.emit()
        self.key("Ctrl+Z")
        self.assertEqual(e.atlas_tri_inside_data, [[6, 9]])
        self.key("Ctrl+Shift+Z")
        self.assertEqual(e.atlas_tri_inside_data, [[8, 7]])
        self.key("Ctrl+Z")
        self.key("Ctrl+Z")
        self.assertEqual(self.w.mesh_guide.mode, "unpaired")
        self.assertFalse(self.w.ccf_lines.item.isVisible())
        e._delete_paired_triangulation_landmark(0)
        self.assertEqual(e.atlas_tri_inside_data, [])
        self.key("Ctrl+Z")
        self.assertEqual(e.atlas_tri_inside_data, [[6, 9]])

    @isolated_gui_test
    def test_blank_portable_copy_keeps_images_and_poses_only(self):
        from driftlessmap.persistence import load_driftlessmap_file
        from driftlessmap.registration_review import RegistrationReview

        e = self.e
        e.sync_sections()
        first = e.section_id
        e.atlas_view.cpage_ctrl.set_val(19)
        e.atlas_view.crotation_ctrl.h_spinbox.setValue(3.5)
        self.pair(7, 10)
        e.working_img_data["img-probe"] = [[80, 90]]
        e.registration_review = RegistrationReview(e.current_registration_fingerprint())
        second = self.root / "other.png"
        cv2.imwrite(str(second), np.full((320, 240, 3), 37, dtype=np.uint8))
        self.assertTrue(e.add_section_from_file(str(second)))
        self.assertIsNone(e.next_undo()[0])
        e.atlas_view.cpage_ctrl.set_val(13)
        self.pair(8, 15)
        before = e.current_registration_fingerprint()
        outlet = self.root / "blank.dmap"
        self.assertTrue(e.save_project_called(blank=True, path=str(outlet)))
        self.assertEqual(e.current_registration_fingerprint(), before)
        self.assertEqual(e.histo_tri_inside_data, [[80, 150]])
        self.assertNotEqual(e.current_project_path, str(outlet))
        doc, error = load_driftlessmap_file(str(outlet), expected_kind="project")
        self.assertIsNone(error)
        self.assertEqual(doc["section_id"], first)
        self.assertEqual(doc["atlas_control"]["coronal_index"], 19)
        self.assertEqual(doc["atlas_control"]["slice_rotation"][0][0], 3.5)
        self.assertEqual(doc["atlas_provenance"]["reference"]["relative_path"], "atlas")
        self.assertIsNone(doc["atlas_provenance"]["reference"]["absolute_path"])
        self.assertTrue(doc["portable_sources"]["histology"])
        (other,) = doc["sections"]["stored"]
        self.assertIn(other["section_id"], doc["portable_sources"]["sections"])
        self.assertEqual(other["summary"]["pairs"], 0)
        self.assertEqual(other["state"]["atlas_control"]["coronal_index"], 13)
        for state in (doc, other["state"]):
            self.assertIsNone(state["img_path"])
            self.assertFalse(state["registration_review"]["fingerprint"])
            self.assertFalse(state["working_img_data"]["img-probe"])
            self.assertIsNone(state["setting_data"]["tri_simplices"])
            for side in ("atlas", "histo"):
                self.assertFalse(state["setting_data"][side + "_tri_inside_data"])
                self.assertEqual(len(state["setting_data"][side + "_tri_onside_data"]), 4)
        e.open_project_file(str(outlet))
        self.assertEqual(e.section_id, first)
        self.assertEqual(e.current_registration_fingerprint(), doc["active_registration"])
        self.assertEqual(int(e.image_view.current_img[0, 0, 0]), 120)
        self.assertTrue(e.switch_section(other["section_id"])[0])
        self.assertEqual(int(e.image_view.current_img[0, 0, 0]), 37)
        self.assertEqual(e.current_registration_fingerprint(), other["summary"]["registration"])
        self.assertIsNone(e.next_undo()[0])
        self.assertIsNone(e.next_redo()[0])
