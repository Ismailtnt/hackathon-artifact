import html
import re
from uuid import uuid4

import streamlit as st

from frontend.demo import scenarios
from src.agent.graph import build_graph, turn
from src.config import Settings
from src.extractor import Extractor
from src.llm import DeepSeek
from src.postprocessor import postprocess
from src.tools.banking import Banking

LABELS = {
    "full_name": "Nom complet", "cin": "CIN", "phone": "Téléphone", "incident_type": "Incident",
    "incident_date": "Date", "amount_mad": "Montant (DH)", "card_last4": "Fin de carte", "city": "Ville",
}
STATUSES = {
    "complete": "Déclaration complète", "needs_clarification": "À compléter",
    "out_of_scope": "Hors périmètre",
}
VERIFICATION = {"verified": "Vérifiée", "retry": "À confirmer",
                "escalated": "Transmise à un conseiller", "pending": "En attente"}
ACTION_NAMES = {"blocked_card": "Carte bloquée", "ticket_id": "Ticket créé",
                "verification_escalation": "Vérification transmise",
                "amount_escalation": "Montant élevé transmis", "uncertain": "Action non confirmée"}
STAGES = {"input": "Message reçu", "input_rejected": "Instruction écartée",
          "extract": "Extraction", "validate": "Validation",
          "provider_error": "Service d’extraction indisponible",
          "bank_policy": "Contrôles bancaires", "reply": "Réponse envoyée"}


def masked(fields):
    visible = dict(fields)
    for key in ("full_name", "cin", "phone"):
        value = visible.get(key)
        if value:
            visible[key] = "••••" if key == "full_name" else f"••••{value[-2:]}"
    return visible


def message_html(content):
    direction = "rtl" if re.search(r"[\u0621-\u064a]", content) else "auto"
    return f'<div class="chat-text" dir="{direction}">{html.escape(content)}</div>'


def start(remote):
    use_remote = bool(remote)
    extractor = Extractor(DeepSeek(Settings.from_env()), postprocess) if use_remote else None
    st.session_state.graph = build_graph(extractor=extractor, bank=Banking())
    st.session_state.thread = uuid4().hex
    st.session_state.snapshot = {}
    st.session_state.demo_turns = []
    st.session_state.stage_history = []
    st.session_state.remote = use_remote


def submit(message):
    try:
        st.session_state.snapshot = turn(st.session_state.graph, st.session_state.thread, message)
        st.session_state.stage_history.append(st.session_state.snapshot["stages"])
    except ValueError:
        st.error("Saisissez un message de 1 à 8 000 caractères.")
    st.rerun()


st.set_page_config(page_title="Assistance bancaire", page_icon="💬", layout="wide")
st.markdown("""
<style>
.chat-text { white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.55; }
.chat-text[dir="rtl"] { text-align: right; }
[data-testid="stMetricValue"] { font-size: 1.25rem; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Session")
    has_key = bool(Settings.from_env().api_key)
    remote = st.checkbox("Autoriser les appels DeepSeek potentiellement payants", disabled=not has_key)
    if remote:
        licensed = st.checkbox("Endpoint autorisé pour les données saisies et les démonstrations")
        remote = remote and licensed
    if "graph" not in st.session_state or st.session_state.get("remote") != bool(remote):
        start(remote)
    st.caption("DeepSeek" if remote else "Extraction locale")
    if st.button("Nouvelle conversation", use_container_width=True):
        start(remote)
        st.rerun()
    demos = scenarios()
    selection = st.selectbox("Scénario de démonstration", list(demos))
    if st.button("Démarrer le scénario", use_container_width=True):
        start(remote)
        st.session_state.demo_turns = list(demos[selection])
        submit(st.session_state.demo_turns.pop(0))
    if st.session_state.demo_turns and st.button("Envoyer le tour suivant", use_container_width=True):
        submit(st.session_state.demo_turns.pop(0))

state = st.session_state.snapshot
st.title("Assistance bancaire")
st.caption("Déclaration d’incident carte ou virement · Banque simulée")

conversation, panel = st.columns([1.65, 1], gap="large")
with conversation:
    if not state:
        st.info("Décrivez votre incident en français, en darija ou en arabizi.")
    for message in state.get("messages", []):
        with st.chat_message(message["role"]):
            st.markdown(message_html(message["content"]), unsafe_allow_html=True)
    prompt = st.chat_input("Décrivez votre incident", max_chars=8000)
    if prompt and prompt.strip():
        submit(prompt)

with panel:
    st.subheader("Votre déclaration")
    if state:
        st.write(STATUSES.get(state.get("status"), "En attente"))
        st.write("Identité · " + VERIFICATION.get(state.get("verification", {}).get("status"), "En attente"))
        visible = masked(state.get("fields", {}))
        st.table([{"Champ": label, "Valeur": str(visible.get(key)) if visible.get(key) is not None else "—"}
                  for key, label in LABELS.items()])
        if state.get("missing"):
            st.caption("À renseigner · " + ", ".join(LABELS[key] for key in state["missing"]))
        actions = state.get("actions", {})
        if actions.get("ticket_id"):
            st.success(f"Ticket {actions['ticket_id']}")
        for action, label in ACTION_NAMES.items():
            if action != "ticket_id" and action in actions:
                st.write(label)
        with st.expander("Vue technique"):
            for stages in st.session_state.stage_history:
                st.write(" → ".join(STAGES.get(stage, stage) for stage in stages))
            if state.get("latency_ms") is not None:
                st.metric("Temps d’extraction", f"{state['latency_ms']:.1f} ms")
            st.json({"status": state["status"], "fields": visible, "missing": state["missing"],
                     "reply": state["reply"]})
    else:
        st.write("Les informations collectées apparaîtront ici.")
