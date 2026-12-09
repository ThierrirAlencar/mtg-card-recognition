import torch
import numpy as np

from PIL import Image
from transformers import AutoImageProcessor, AutoModel


class CardEmbedder:

    MODEL_NAME = "facebook/dinov2-small"

    def __init__(self, device="cpu"):

        self.device = torch.device(device)

        self.processor = AutoImageProcessor.from_pretrained(
            self.MODEL_NAME
        )

        self.model = AutoModel.from_pretrained(
            self.MODEL_NAME
        )

        self.model.to(self.device)
        self.model.eval()

        self.embedding_size = self.model.config.hidden_size

    @staticmethod
    def prepare_image(image):
        """
        Preserva a proporção da carta,
        evitando cortes indesejados.
        """

        if isinstance(image, str):
            image = Image.open(image)

        elif isinstance(image, np.ndarray):
            image = Image.fromarray(
                image[:, :, ::-1]
            )

        image = image.convert("RGB")

        width, height = image.size
        size = max(width, height)

        canvas = Image.new(
            "RGB",
            (size, size),
            (127, 127, 127)
        )

        x = (size - width) // 2
        y = (size - height) // 2

        canvas.paste(image, (x, y))

        return canvas

    @torch.inference_mode()
    def encode(self, image):

        image = self.prepare_image(image)

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        outputs = self.model(**inputs)

        # Utiliza a representação do token CLS
        embedding = outputs.last_hidden_state[:, 0, :]

        # Normalização L2
        embedding = torch.nn.functional.normalize(
            embedding,
            p=2,
            dim=1
        )

        return embedding.cpu().numpy().astype(
            np.float32
        )
