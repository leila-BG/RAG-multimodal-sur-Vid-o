

"""
STREAMLIT APP : recherche dans une vidéo (SigLIP2 + Chroma)

Fonctionnalités :
- Recherche par texte :
    Question -> frames les plus proches -> lecture au bon moment.

- Recherche par image :
    Image requête -> frames ressemblantes
    -> verdict OUI / PROCHE / NON.

Lancement :
uv run streamlit run app.py
"""

from pathlib import Path

import streamlit as st

from PIL import Image, UnidentifiedImageError

from siglip_utils import (
    DEVICE,
    SIGLIP_MODEL,
    load_siglip_model
)

from video_indexer import (
    INTERVALLE,
    VIDEOS_DIR,
    changer_video,
    index_video,
    mmss,
    nb_frames_indexees,
    video_courante
)

from video_retriever import (
    search_images,
    search_similar_images
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

st.set_page_config(
    layout="wide",
    page_title="VideoRAG : SigLIP2 + Chroma"
)


# =====================================================
# 2. PARAMÈTRES
# =====================================================

# Seuils de similarité image-image
SEUIL_EXISTE = 0.90
SEUIL_RESSEMBLE = 0.75

# Extensions vidéo acceptées
EXTENSIONS = [
    "mp4",
    "mov",
    "avi",
    "mkv",
    "webm"
]


# =====================================================
# 3. CHARGEMENT DU MODÈLE SIGLIP2
# =====================================================

@st.cache_resource(show_spinner="Chargement de SigLIP2...")
def init_model():
    """
    Charge SigLIP2 une seule fois
    pour tout le serveur Streamlit.
    """
    return load_siglip_model()


# =====================================================
# 4. AFFICHAGE DES RÉSULTATS
# =====================================================

def show_results(resultats, onglet):
    """
    Affiche les frames retrouvées avec leurs scores,
    puis permet de lire la vidéo au timestamp choisi.
    """

    if not resultats:
        st.warning("Aucun résultat.")
        return

    st.subheader("🖼️ Frames retrouvées dans la vidéo")

    # Timestamp du meilleur résultat par défaut
    debut = resultats[0]["timestamp"]

    # Création des colonnes
    colonnes = st.columns(len(resultats))

    for i, (col, r) in enumerate(zip(colonnes, resultats)):

        # Vérifier si l'image existe
        if Path(r["chemin"]).exists():

            # Afficher la frame
            col.image(
                r["chemin"],
                caption=f"{mmss(r['timestamp'])} — rang {i + 1}"
            )

            # Afficher le score de similarité
            col.caption(
                f"Similarité cosinus : {1 - r['distance']:.3f}"
            )

            # Bouton de lecture
            if col.button(
                "▶ Lire",
                key=f"{onglet}_{i}",
                width="stretch"
            ):
                debut = r["timestamp"]

    # Lecture de la vidéo
    st.subheader(
        f"Lecture à partir de {mmss(debut)}"
    )

    st.video(
        str(video_courante()),
        start_time=int(debut)
    )


# =====================================================
# 5. RECHERCHE PAR TEXTE
# =====================================================

def text_search_tab(n_results):
    """
    Question textuelle -> embeddings SigLIP2
    -> recherche des frames dans ChromaDB.
    """

    question = st.text_input(
        "Pose ta question (en anglais de préférence) :",
        placeholder="Ex. : a man replacing a filter bag"
    )

    if question.strip():

        with st.spinner(
            "Recherche des frames les plus pertinentes..."
        ):

            resultats = search_images(
                question,
                n_results
            )

        show_results(
            resultats,
            "texte"
        )


# =====================================================
# 6. RECHERCHE PAR IMAGE
# =====================================================

def image_search_tab(n_results):
    """
    Image requête -> embedding SigLIP2
    -> recherche des frames ressemblantes
    -> verdict OUI / PROCHE / NON.
    """

    uploaded = st.file_uploader(
        "Dépose une image :",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded is None:
        return

    # Lire l'image
    try:
        img = Image.open(uploaded)
        img.load()

    except (UnidentifiedImageError, OSError):

        st.error(
            "Ce fichier n'est pas une image lisible."
        )

        return

    # Afficher l'image recherchée
    col_query, _ = st.columns([1, 3])

    col_query.image(
        img,
        caption="Image requête"
    )

    # Recherche dans ChromaDB
    with st.spinner(
        "Recherche des frames ressemblantes..."
    ):

        resultats = search_similar_images(
            img,
            n_results
        )

    # Vérifier les résultats
    if resultats:

        # Score du meilleur résultat
        score = 1 - resultats[0]["distance"]

        # Déterminer le verdict
        if score >= SEUIL_EXISTE:

            st.success(
                f"OUI : l'image est dans la vidéo "
                f"(cosinus {score:.2f})"
            )

        elif score >= SEUIL_RESSEMBLE:

            st.warning(
                f"PROCHE : une frame similaire existe "
                f"(cosinus {score:.2f})"
            )

        else:

            st.error(
                f"NON : image introuvable dans la vidéo "
                f"(cosinus {score:.2f})"
            )

    # Afficher les frames retrouvées
    show_results(
        resultats,
        "image"
    )


# =====================================================
# 7. INDEXATION DE LA VIDÉO
# =====================================================

def indexer():
    """
    Indexe la vidéo avec une barre de progression.

    Retour :
        (type de message, texte)
    """

    barre = st.progress(
        0.0,
        text="Lecture de la vidéo..."
    )

    try:

        n = index_video(
            progression=lambda f, m: barre.progress(
                f,
                text=m
            )
        )

        return (
            "success",
            f"{n} nouvelle(s) frame(s) indexée(s) !"
        )

    except Exception as e:

        return (
            "error",
            f"Indexation impossible : {e}"
        )


# =====================================================
# 8. CHARGEMENT D'UNE NOUVELLE VIDÉO
# =====================================================

def charger_video(fichier):
    """
    Vidéo téléversée :
    - copie dans data/videos/
    - remplace la vidéo courante
    - vide l'ancien index
    - indexe la nouvelle vidéo.

    Ne fait rien si c'est déjà la vidéo courante.
    """

    nouvelle = VIDEOS_DIR / Path(fichier.name).name

    # Vérifier si cette vidéo est déjà chargée
    deja_courante = (
        nouvelle.resolve() == video_courante().resolve()
        and nouvelle.exists()
        and nouvelle.stat().st_size == fichier.size
    )

    if deja_courante:
        return

    # Créer le dossier des vidéos
    VIDEOS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Enregistrer la vidéo
    nouvelle.write_bytes(
        fichier.getbuffer()
    )

    # Changer la vidéo et vider l'ancien index
    changer_video(nouvelle)

    # Indexer la nouvelle vidéo
    st.session_state.message = indexer()

    # Actualiser l'application
    st.rerun()


# =====================================================
# 9. FONCTION PRINCIPALE
# =====================================================

def main():

    # Charger le modèle SigLIP2
    init_model()

    # -------------------------------------------------
    # BARRE LATÉRALE
    # -------------------------------------------------

    with st.sidebar:

        st.header("Vidéo")

        # Téléverser une vidéo
        fichier = st.file_uploader(
            "📂 Charger une vidéo à indexer",
            type=EXTENSIONS
        )

        st.header("Paramètres")

        # Nombre de frames à retrouver
        n_results = st.slider(
            "Nombre de frames à retrouver",
            1,
            6,
            3
        )

        st.caption(
            f"Retriever : SigLIP2 `{SIGLIP_MODEL}` "
            f"({DEVICE}) + Chroma"
        )

    # -------------------------------------------------
    # TITRE
    # -------------------------------------------------

    st.title(
        "🎬 VideoRAG : recherche dans une vidéo"
    )

    # Charger une vidéo si nécessaire
    if fichier is not None:
        charger_video(fichier)

    # -------------------------------------------------
    # INFORMATIONS SUR LA VIDÉO
    # -------------------------------------------------

    nb = nb_frames_indexees()

    col1, col2 = st.columns([3, 1])

    col1.caption(
        f"{video_courante().name} — "
        f"{nb} frames indexées "
        f"(une toutes les {INTERVALLE} s)"
    )

    # -------------------------------------------------
    # BOUTON INDEXATION
    # -------------------------------------------------

    if col2.button(
        "🔄 Indexer la vidéo",
        type="primary" if nb == 0 else "secondary"
    ):

        st.session_state.message = indexer()

        st.rerun()

    # -------------------------------------------------
    # AFFICHAGE DU MESSAGE
    # -------------------------------------------------

    if message := st.session_state.pop(
        "message",
        None
    ):

        getattr(st, message[0])(
            message[1]
        )

    # -------------------------------------------------
    # VÉRIFICATION DE L'INDEX
    # -------------------------------------------------

    if nb == 0:

        st.info(
            "La vidéo n'est pas encore indexée : "
            "cliquez sur « Indexer la vidéo »."
        )

        return

    # -------------------------------------------------
    # ONGLETS DE RECHERCHE
    # -------------------------------------------------

    tab_text, tab_image = st.tabs(
        [
            "📝 Recherche par texte",
            "🖼️ Recherche par image"
        ]
    )

    # Onglet recherche textuelle
    with tab_text:

        text_search_tab(
            n_results
        )

    # Onglet recherche par image
    with tab_image:

        image_search_tab(
            n_results
        )


# =====================================================
# 10. POINT D'ENTRÉE
# =====================================================

if __name__ == "__main__":
    main()
