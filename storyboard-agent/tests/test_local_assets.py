"""
Unit tests for Local Assets Scanner and Loader Tools.
Tests scanning folders, filtering images and documents, path extraction, and ADK tool wrappers.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

AGENT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if AGENT_ROOT not in sys.path:
    sys.path.insert(0, AGENT_ROOT)

from tools.local_assets_tool import (
    scan_local_assets_fn,
    load_local_asset_fn,
    extract_folder_paths_from_text,
    scan_local_assets_tool,
    load_local_asset_tool
)


class MockContext:
    def __init__(self):
        self.state = {}


class TestLocalAssets(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_local_assets_")
        # Create mock images
        self.img1 = os.path.join(self.test_dir, "portrait_aurangzeb.png")
        self.img2 = os.path.join(self.test_dir, "battle_map.jpg")
        with open(self.img1, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
        with open(self.img2, "wb") as f:
            f.write(b"\xff\xd8\xff\xe0" + b"\x00" * 100)

        # Create mock document
        self.doc1 = os.path.join(self.test_dir, "deccan_lore.md")
        with open(self.doc1, "w", encoding="utf-8") as f:
            f.write("# Deccan Campaign History\n\nPrince Kam Bakhsh was the youngest son of Aurangzeb.")

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_scan_local_assets_fn(self):
        result = scan_local_assets_fn(self.test_dir)
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["image_count"], 2)
        self.assertEqual(result["document_count"], 1)
        self.assertEqual(result["total_count"], 3)

        filenames = [item["filename"] for item in result["images"]]
        self.assertIn("portrait_aurangzeb.png", filenames)
        self.assertIn("battle_map.jpg", filenames)

    def test_load_local_asset_fn(self):
        # Load image asset
        res_img = load_local_asset_fn(self.img1)
        self.assertEqual(res_img["status"], "SUCCESS")
        self.assertTrue(res_img["is_image"])
        self.assertFalse(res_img["is_document"])

        # Load doc asset
        res_doc = load_local_asset_fn(self.doc1)
        self.assertEqual(res_doc["status"], "SUCCESS")
        self.assertTrue(res_doc["is_document"])
        self.assertIn("content_snippet", res_doc)
        self.assertIn("Prince Kam Bakhsh", res_doc["content_snippet"])

    def test_extract_folder_paths_from_text(self):
        text = f"Create a 2 part storyboard using assets from '{self.test_dir}' for historical lore."
        paths = extract_folder_paths_from_text(text)
        self.assertEqual(len(paths), 1)
        self.assertEqual(os.path.normpath(paths[0]), os.path.normpath(self.test_dir))

    def test_adk_tool_wrappers(self):
        ctx = MockContext()
        scan_json = scan_local_assets_tool(ctx, self.test_dir)
        data = json.loads(scan_json)
        self.assertEqual(data["status"], "SUCCESS")
        self.assertIn("local_assets", ctx.state)
        self.assertIn(os.path.abspath(self.test_dir), ctx.state["local_assets"])

        load_json = load_local_asset_tool(ctx, self.doc1)
        load_data = json.loads(load_json)
        self.assertEqual(load_data["status"], "SUCCESS")
        self.assertIn("Prince Kam Bakhsh", load_data["content_snippet"])


if __name__ == "__main__":
    unittest.main()
