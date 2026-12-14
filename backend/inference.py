"""Shared leaf-presence check followed by residual disease classification."""
import torch
from PIL import ImageOps
from backend.preprocessing import make_transform, prepare_image, leaf_transform
from backend.models.leaf_cnn import LeafCNN
from backend.models.residual_cnn import ResidualCNN
from backend.paths import LEAF_CHECKPOINT, DISEASE_CHECKPOINT


class LeafDiseasePredictor:
    """Load both models once and reuse their evaluation transforms."""

    def __init__(self):
        # Preserve the app's CPU deployment for small single-image requests.
        torch.set_num_threads(4)
        for path in [LEAF_CHECKPOINT, DISEASE_CHECKPOINT]:
            if not path.is_file():
                raise FileNotFoundError(f"Required checkpoint missing: {path}. See README.md for setup.")
        leaf = torch.load(LEAF_CHECKPOINT, map_location="cpu", weights_only=True)
        disease = torch.load(DISEASE_CHECKPOINT, map_location="cpu", weights_only=True)
        if (leaf["architecture"] != "LeafCNN" or leaf["input_size"] != 128
                or leaf["classes"] != ["non_leaf", "leaf"]):
            raise ValueError("Expected the 128-pixel binary LeafCNN checkpoint.")
        if disease["architecture"] != "ResidualCNN" or disease["input_size"] != 128:
            raise ValueError("Expected the 128-pixel ResidualCNN checkpoint.")
        self.threshold = float(leaf["threshold"])
        if not 0 < self.threshold < 1:
            raise ValueError("Invalid leaf detection threshold.")
        self.leaf_epoch, self.disease_epoch = leaf["epoch"], disease["epoch"]
        self.classes = disease["classes"]
        if len(self.classes) != 38 or any("___" not in name for name in self.classes):
            raise ValueError("Disease checkpoint needs 38 plant___condition labels.")
        self.leaf_model = LeafCNN()
        self.leaf_model.load_state_dict(leaf["weights"])
        self.leaf_model.eval()
        self.disease_model = ResidualCNN()
        self.disease_model.load_state_dict(disease["weights"])
        self.disease_model.eval()
        self.leaf_transform = leaf_transform(training=False)
        self.disease_transform = make_transform(training=False)

    @torch.inference_mode()
    def predict(self, photo):
        rgb = ImageOps.exif_transpose(photo).convert("RGB")
        # Add the batch dimension: (3,128,128) -> (1,3,128,128).
        leaf_batch = self.leaf_transform(rgb).unsqueeze(0)
        score = self.leaf_model(leaf_batch).sigmoid().item()
        detected = score >= self.threshold
        result = dict(leaf=dict(detected=detected, score=score, threshold=self.threshold,
                                model="LeafCNN", epoch=self.leaf_epoch), predictions=[])
        if not detected:
            result["message"] = "The model did not detect a leaf. Try a clear, close-up leaf photograph."
            return result  # Rejected uploads never run disease classification.
        batch = prepare_image(rgb, self.disease_transform).unsqueeze(0)
        probabilities, indices = self.disease_model(batch).softmax(dim=1)[0].topk(3)
        for index, probability in zip(indices.tolist(), probabilities.tolist()):
            label = self.classes[index]
            plant, condition = label.split("___", 1)
            result["predictions"].append(dict(label=label, plant=plant.replace("_", " ").strip(),
                                               condition=condition.replace("_", " ").strip(),
                                               score=probability))
        result.update(model="ResidualCNN", epoch=self.disease_epoch)
        return result
