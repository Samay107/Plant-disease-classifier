"""Check the leaf gate, API validation and shared inference behavior."""
import io
import unittest
from unittest.mock import patch

import torch
from PIL import Image
from backend.paths import LEAF_CHECKPOINT, DISEASE_CHECKPOINT

if not LEAF_CHECKPOINT.is_file() or not DISEASE_CHECKPOINT.is_file():
    raise unittest.SkipTest("Trained checkpoints required for inference integration tests; see README.md.")

from backend.app import app, predictor


class PredictionTests(unittest.TestCase):
    def test_frontend_files_are_served_from_new_folder(self):
        client = app.test_client()
        page = client.get("/")
        self.assertIn(b'id="upload-form"', page.data)
        for path in ["/static/app.js", "/static/style.css"]:
            with client.get(path) as response:
                self.assertEqual(response.status_code, 200)

    def upload(self, image=None):
        photo = image or Image.new("RGB", (40, 60), "green")
        stream = io.BytesIO()
        photo.save(stream, format="PNG")
        stream.seek(0)
        return app.test_client().post("/predict", data={"image": (stream, "photo.png")})

    def test_rejection_skips_disease_model(self):
        with patch.object(predictor.leaf_model, "forward", return_value=torch.tensor([-20.])), \
                patch.object(predictor.disease_model, "forward") as disease:
            response = self.upload()
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json["leaf"]["detected"])
        self.assertEqual(response.json["predictions"], [])
        disease.assert_not_called()

    def test_threshold_boundary_runs_disease_model(self):
        # sigmoid(0) == 0.5: the saved >= comparison accepts the boundary.
        logits = torch.arange(38, dtype=torch.float32).unsqueeze(0)
        with patch.object(predictor.leaf_model, "forward", return_value=torch.tensor([0.])), \
                patch.object(predictor.disease_model, "forward", return_value=logits) as disease:
            response = self.upload()
        self.assertTrue(response.json["leaf"]["detected"])
        self.assertEqual(response.json["predictions"][0]["label"], predictor.classes[37])
        self.assertEqual(len(response.json["predictions"]), 3)
        disease.assert_called_once()

    def test_real_models_match_direct_inference(self):
        # Identical pixels must give identical API/direct (CLI pipeline) outputs.
        photo = Image.new("RGB", (67, 49), (40, 120, 20))
        expected = predictor.predict(photo)
        self.assertEqual(self.upload(photo).json, expected)
        self.assertEqual(expected["leaf"]["epoch"], 3)

    def test_invalid_uploads(self):
        client = app.test_client()
        self.assertEqual(client.post("/predict").status_code, 400)
        self.assertEqual(client.post("/predict", data={"image": (io.BytesIO(b"invalid"), "x.png")}).status_code, 400)
        self.assertEqual(client.post("/predict", data=b"x" * (11 * 1024 * 1024),
                                     content_type="application/octet-stream").status_code, 413)
        self.assertEqual(client.get("/").status_code, 200)


if __name__ == "__main__":
    unittest.main()
