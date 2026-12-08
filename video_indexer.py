
"""
INDEXATION : frames de la vidéo -> SigLIP2 -> Chroma.

Lancement :
    uv run python video_indexer.py

Version pour UNE seule vidéo à la fois :
la vidéo courante (VIDEO_PATH par défaut).

changer_video() choisit une autre vidéo
et vide l'index de la précédente.
"""

from pathlib import Path

import chromadb
import cv2

from langchain_chroma import Chroma
from PIL import Image

from siglip_utils import embed_images


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent  # dossier du projet

VIDEOS_DIR = ROOT / "data" / "videos"

VIDEO_PATH = VIDEOS_DIR / "maintenance.mp4"  # vidéo par défaut

VIDEO_COURANTE = ROOT / "data" / "video_courante.txt"

FRAMES_DIR = ROOT / "data" / "frames"

CHROMA_DIR = ROOT / "data" / "chroma_db"

COLLECTION = "video_frames"

INTERVALLE = 1.0  # une frame chaque seconde

MAX_SIDE = 640  # taille maximale des images enregistrées

BATCH_SIZE = 16  # nombre d'images encodées ensemble par SigLIP2


# ============================================================
# 2. INITIALISATION DE CHROMADB
# ============================================================

# Base Chroma persistante (via LangChain), distance cosinus.
# Pas de fonction d'embedding : les vecteurs sont calculés par SigLIP2.

client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

base = Chroma(
    client=client,
    collection_name=COLLECTION,
    collection_configuration={
        "hnsw": {"space": "cosine"}
    }
)


# ============================================================
# 3. CONVERSION DU TEMPS EN FORMAT MM:SS
# ============================================================

def mmss(secondes):
    """
    Convertit les secondes en format minutes:secondes.

    Exemple :
        75.0 -> '01:15'
    """

    return f"{int(secondes // 60):02d}:{int(secondes % 60):02d}"


# ============================================================
# 4. NOMBRE DE FRAMES INDEXÉES
# ============================================================

def nb_frames_indexees():
    """
    Nombre de frames déjà dans la base.

    Retourne 0 si la vidéo n'est pas encore indexée.
    """

    return base._collection.count()


# ============================================================
# 5. RÉCUPÉRER LA VIDÉO COURANTE
# ============================================================

def video_courante():
    """
    La vidéo à indexer :
    la dernière choisie, sinon VIDEO_PATH.
    """

    if VIDEO_COURANTE.exists():
        return Path(
            VIDEO_COURANTE.read_text(
                encoding="utf-8"
            ).strip()
        )

    return VIDEO_PATH


# ============================================================
# 6. CHANGER DE VIDÉO
# ============================================================

def changer_video(chemin):
    """
    Choisit une nouvelle vidéo :
    vide la base et les frames de la précédente.
    """

    # Récupérer les identifiants existants
    ids = base.get(include=[])["ids"]

    # Supprimer les anciennes données de Chroma
    if ids:
        base._collection.delete(ids=ids)

    # Supprimer les anciennes images
    for image in FRAMES_DIR.glob("*.jpg"):
        image.unlink()

    # Créer le dossier parent si nécessaire
    VIDEO_COURANTE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Mémoriser la nouvelle vidéo
    VIDEO_COURANTE.write_text(
        str(Path(chemin).resolve()),
        encoding="utf-8"
    )


# ============================================================
# 7. INDEXATION DE LA VIDÉO
# ============================================================

def index_video(progression=None):
    """
    Extrait une frame toutes les INTERVALLE secondes,
    l'encode avec SigLIP2 et l'enregistre dans Chroma,
    par lots.

    Les frames déjà indexées sont sautées :
    une indexation interrompue reprend.

    Retourne le nombre de frames ajoutées.
    """

    video = video_courante()

    # Vérifier que la vidéo existe
    if not video.exists():
        raise FileNotFoundError(
            f"Vidéo introuvable : {video}"
        )

    # --------------------------------------------------------
    # Ouvrir la vidéo
    # --------------------------------------------------------

    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        raise ValueError(
            f"Impossible d'ouvrir la vidéo {video.name}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps > 0:  # FPS absent (0 ou NaN)
        fps = 25

    # Nombre de frames entre deux captures
    pas = max(
        1,
        round(fps * INTERVALLE)
    )

    # Frames attendues
    total = max(
        1,
        int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // pas + 1
    )

    # Créer le dossier des frames
    FRAMES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Récupérer les frames déjà indexées
    deja_indexees = set(
        base.get(include=[])["ids"]
    )

    # --------------------------------------------------------
    # Initialisation des lots
    # --------------------------------------------------------

    images = []
    ids = []
    documents = []
    metadatas = []

    numero = 0
    frame_id = 0
    ajoutees = 0

    # --------------------------------------------------------
    # Parcourir les frames vidéo
    # --------------------------------------------------------

    while cap.grab():

        # Garder une frame toutes les INTERVALLE secondes
        if numero % pas == 0:

            timestamp = numero / fps

            nom_img = (
                f"frame_{frame_id:04d}_{timestamp:06.1f}s.jpg"
            )

            frame_id += 1

            # Ignorer les frames déjà indexées
            if nom_img not in deja_indexees:

                ok, frame = cap.retrieve()

                if ok:

                    # Conversion BGR vers RGB
                    img = Image.fromarray(
                        cv2.cvtColor(
                            frame,
                            cv2.COLOR_BGR2RGB
                        )
                    )

                    # Redimensionner sans déformer l'image
                    img.thumbnail(
                        (MAX_SIDE, MAX_SIDE)
                    )

                    # Sauvegarder la frame
                    img.save(
                        FRAMES_DIR / nom_img,
                        quality=90
                    )

                    images.append(img)

                    ids.append(nom_img)

                    documents.append(
                        f"{video.name} - frame à {mmss(timestamp)}"
                    )

                    metadatas.append({
                        "image": nom_img,
                        "timestamp": timestamp
                    })

                    # ------------------------------------------------
                    # Lot plein : encoder avec SigLIP2
                    # et enregistrer dans Chroma
                    # ------------------------------------------------

                    if len(images) == BATCH_SIZE:

                        base._collection.add(
                            ids=ids,
                            embeddings=embed_images(images),
                            documents=documents,
                            metadatas=metadatas
                        )

                        ajoutees += len(images)

                        images = []
                        ids = []
                        documents = []
                        metadatas = []

            # Afficher la progression
            if progression:
                progression(
                    min(frame_id / total, 0.99),
                    f"Indexation... {frame_id}/{total} frames"
                )

        numero += 1

    # Libérer la vidéo
    cap.release()

    # --------------------------------------------------------
    # Enregistrer le dernier lot incomplet
    # --------------------------------------------------------

    if images:

        base._collection.add(
            ids=ids,
            embeddings=embed_images(images),
            documents=documents,
            metadatas=metadatas
        )

        ajoutees += len(images)

    # --------------------------------------------------------
    # Vérification finale
    # --------------------------------------------------------

    if frame_id == 0:
        raise ValueError(
            f"Aucune frame lue dans {video.name}"
        )

    if progression:
        progression(
            1.0,
            f"{frame_id} frames traitées"
        )

    return ajoutees


# ============================================================
# 8. EXÉCUTION PRINCIPALE
# ============================================================

if __name__ == "__main__":

    print("========== VideoRAG ==========")

    print(
        "Vidéo courante :",
        video_courante()
    )

    print(
        "Frames déjà indexées :",
        nb_frames_indexees()
    )

    nombre = index_video()

    print("\n========== RÉSULTAT ==========")

    print(
        f"Nouvelles frames ajoutées : {nombre}"
    )

    print(
        f"Total des frames dans Chroma : "
        f"{nb_frames_indexees()}"
    )

    print("Indexation terminée !")
