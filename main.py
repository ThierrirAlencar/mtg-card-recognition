from app.server import create_app

import requests

import argparse
import cv2
import json

from pathlib import Path

from app.vision.card_detector import detect_card
from app.vision.text_recognition import extract_card_title
from app.services.scryfall import find_card


def recognize(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Não foi possível abrir a imagem.")

    # 1. Detectar e corrigir a carta
    card_image = detect_card(image)

    # 2. Extrair o nome
    ocr_result = extract_card_title(card_image)

    title = ocr_result["title"]

    # 3. Consultar Scryfall
    card_data = find_card(title)

    if card_data is None:
        raise ValueError(
            f"Carta não encontrada: {title}"
        )

    # 4. Salvar imagens intermediárias
    output_dir = Path("data/.processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(
        str(output_dir / "detected_card.jpg"),
        card_image
    )

    cv2.imwrite(
        str(output_dir / "title_region.jpg"),
        ocr_result["region"]
    )

    return {
        "ocr": {
            "extracted_name": title,
            "confidence": ocr_result["confidence"]
        },
        "card": card_data
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "image",
        help="Caminho da imagem da carta"
    )

    args = parser.parse_args()

    result = recognize(args.image)

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    ))


# app = create_app()

# if __name__=="__main__":
#    app.run("0.0.0.0", 7665, False)