import cv2
import pytesseract

from pytesseract import Output


def extract_card_title(card_image):
    height, width = card_image.shape[:2]

    # Região superior da carta
    title_region = card_image[
        int(height * 0.045):int(height * 0.125),
        int(width * 0.06):int(width * 0.88)
    ]

    gray = cv2.cvtColor(title_region, cv2.COLOR_BGR2GRAY)
    blue, green, red = cv2.split(title_region)

    # Aumenta a resolução para facilitar o OCR
    enlarged = cv2.resize(
        gray,
        None,
        fx=4,
        fy=4,
        interpolation=cv2.INTER_CUBIC
    )

    normalized = cv2.normalize(enlarged, None, 0, 255, cv2.NORM_MINMAX)
    red_enlarged = cv2.resize(
        red,
        None,
        fx=4,
        fy=4,
        interpolation=cv2.INTER_CUBIC
    )
    red_normalized = cv2.normalize(
        red_enlarged,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    # Duas versões para testar diferentes condições
    variants = [
        cv2.threshold(
            normalized,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1],
        normalized,
        cv2.threshold(
            red_normalized,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]
    ]

    best_text = ""
    best_confidence = -1

    for variant in variants:
        result = pytesseract.image_to_data(
            variant,
            lang="eng",
            config="--psm 6",
            output_type=Output.DICT
        )

        words = []
        confidences = []

        for text, confidence in zip(
            result["text"],
            result["conf"]
        ):
            text = text.strip()

            try:
                confidence = float(confidence)
            except ValueError:
                continue

            if text and confidence >= 0:
                words.append(text)
                confidences.append(confidence)

        if not words:
            continue

        average_confidence = sum(confidences) / len(confidences)
        extracted = " ".join(words)

        if len(extracted) < 3 or len(words) > 5:
            continue

        if average_confidence > best_confidence:
            best_confidence = average_confidence
            best_text = extracted

    if not best_text:
        raise ValueError("Não foi possível reconhecer o nome da carta.")

    return {
        "title": best_text,
        "confidence": round(best_confidence, 2),
        "region": title_region
    }