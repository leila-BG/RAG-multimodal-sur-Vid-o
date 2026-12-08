
"""
RECHERCHE (retriever) :
Question ou image -> frames de la vidéo les plus proches.

Lancement :
uv run python video_retriever.py
"""

from PIL import Image, ImageOps

from siglip_utils import embed_image, embed_text

from video_indexer import (
    FRAMES_DIR,
    base,
    mmss,
    nb_frames_indexees
)


# Question utilisée pour tester la recherche
QUESTION = "a technician inspecting a machine"

# Nombre de frames à retourner
TOP_K = 5


def _chercher(vecteur, n_results):
    """
    Recherche les frames les plus proches d'un vecteur.

    Paramètres :
        vecteur : embedding de la question ou de l'image.
        n_results : nombre maximum de résultats.

    Retour :
        Liste de dictionnaires contenant :
        - image
        - timestamp
        - chemin
        - distance
    """

    # Vérifier si la vidéo est indexée
    nb = nb_frames_indexees()

    if nb == 0:
        return []

    # Recherche par similarité vectorielle dans ChromaDB
    trouves = base.similarity_search_by_vector_with_relevance_scores(
        vecteur,
        k=min(n_results, nb)
    )

    # Préparer les résultats
    return [
        dict(
            doc.metadata,
            chemin=str(FRAMES_DIR / doc.metadata["image"]),
            distance=distance
        )
        for doc, distance in trouves
    ]


def search_images(query, n_results=TOP_K):
    """
    Recherche textuelle :

    Question
        -> embedding texte avec SigLIP2
        -> recherche dans ChromaDB
        -> frames les plus proches.
    """

    if not query.strip():
        return []

    # Transformer la question en vecteur
    vecteur = embed_text(query)

    # Rechercher les frames correspondantes
    return _chercher(vecteur, n_results)


def search_similar_images(img, n_results=TOP_K):
    """
    Recherche par image :

    Image requête
        -> embedding image avec SigLIP2
        -> recherche dans ChromaDB
        -> frames les plus ressemblantes.

    exif_transpose :
        Corrige automatiquement l'orientation des photos
        prises avec un téléphone.
    """

    # Corriger l'orientation de l'image
    img = ImageOps.exif_transpose(img)

    # Transformer l'image en vecteur
    vecteur = embed_image(img)

    # Rechercher les images similaires
    return _chercher(vecteur, n_results)


# Point d'entrée du programme
if __name__ == "__main__":

    # Recherche à partir de la question
    resultats = search_images(QUESTION)

    # Vérifier si la vidéo est indexée
    if not resultats:
        raise SystemExit(
            "La vidéo n'est pas indexée : "
            "lancer d'abord video_indexer.py"
        )

    # Afficher la question
    print(f'Question : "{QUESTION}"')

    # Afficher les résultats
    for r in resultats:
        print(
            f"{mmss(r['timestamp'])} "
            f"cosinus {1 - r['distance']:.3f} "
            f"{r['image']}"
        )
