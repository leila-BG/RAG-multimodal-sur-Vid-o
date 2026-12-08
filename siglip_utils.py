
"""
SigLIP2 (via OpenCLIP) — chargement du modèle et vectorisation
des images et des textes.

SigLIP2 place les images et les textes dans le même espace vectoriel.
On peut donc rechercher une frame avec une phrase ou avec une image.
"""

from functools import lru_cache

import open_clip
import torch

from PIL import Image


# ============================================================
# 1. CONFIGURATION DU MODÈLE
# ============================================================

# Modèle SigLIP2 : ViT-B/16
SIGLIP_MODEL = "ViT-B-16-SigLIP2"

# Poids préentraînés sur WebLI
SIGLIP_PRETRAINED = "webli"

# Utiliser le GPU si disponible, sinon le CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# 2. CHARGEMENT DU MODÈLE
# ============================================================

@lru_cache(maxsize=1)
def load_siglip_model():
    """
    Charge le modèle SigLIP2 une seule fois.

    Retourne :
        model      : modèle SigLIP2
        preprocess : transformation des images
        tokenizer  : tokenizer des textes
    """

    model, _, preprocess = open_clip.create_model_and_transforms(
        SIGLIP_MODEL,
        pretrained=SIGLIP_PRETRAINED,
        device=DEVICE
    )

    model.eval()

    tokenizer = open_clip.get_tokenizer(SIGLIP_MODEL)

    return model, preprocess, tokenizer


# ============================================================
# 3. VECTORISATION DES IMAGES
# ============================================================

@torch.inference_mode()
def embed_images(imgs: list[Image.Image]) -> list[list[float]]:
    """
    Transforme plusieurs images en vecteurs numériques.

    Les images sont traitées en batch pour améliorer
    les performances.
    """

    if not imgs:
        return []

    model, preprocess, _ = load_siglip_model()

    # Prétraitement des images
    lot = torch.stack([
        preprocess(img.convert("RGB"))
        for img in imgs
    ]).to(DEVICE)

    # Extraction des caractéristiques visuelles
    features = model.encode_image(lot)

    # Normalisation des vecteurs
    features /= features.norm(dim=-1, keepdim=True)

    return features.cpu().tolist()


# ============================================================
# 4. VECTORISATION D'UNE IMAGE
# ============================================================

def embed_image(img: Image.Image) -> list[float]:
    """
    Transforme une seule image en vecteur.
    """

    return embed_images([img])[0]


# ============================================================
# 5. VECTORISATION DU TEXTE
# ============================================================

@torch.inference_mode()
def embed_text(text: str) -> list[float]:
    """
    Transforme une phrase en vecteur numérique.

    Ce vecteur appartient au même espace vectoriel
    que les embeddings des images.
    """

    model, _, tokenizer = load_siglip_model()

    # Tokenisation du texte
    tokens = tokenizer([text.strip()]).to(DEVICE)

    # Extraction des caractéristiques textuelles
    features = model.encode_text(tokens)

    # Normalisation
    features /= features.norm(dim=-1, keepdim=True)

    return features[0].cpu().tolist()
