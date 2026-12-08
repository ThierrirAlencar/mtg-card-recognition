import requests


BASE_URL = "https://api.scryfall.com"

HEADERS = {
    "User-Agent": "MTGCardRecognition/0.1",
    "Accept": "application/json"
}


def _card_details(card):
    image_uris = card.get("image_uris")

    # Cartas com múltiplas faces
    if not image_uris:
        faces = card.get("card_faces", [])
        if faces:
            image_uris = faces[0].get("image_uris", {})

    return {
        "id": card.get("id"),
        "name": card.get("name"),
        "set": card.get("set"),
        "set_name": card.get("set_name"),
        "collector_number": card.get("collector_number"),
        "rarity": card.get("rarity"),
        "type_line": card.get("type_line"),
        "mana_cost": card.get("mana_cost"),
        "oracle_text": card.get("oracle_text"),
        "image": (
            image_uris.get("normal")
            if image_uris else None
        )
    }


def find_card(name):
    response = requests.get(
        f"{BASE_URL}/cards/named",
        params={"fuzzy": name},
        headers=HEADERS,
        timeout=15
    )

    if response.status_code == 404:
        return None

    response.raise_for_status()

    return _card_details(response.json())