import html
import json
import re
from os import environ
from pathlib import Path
from uuid import uuid4

import streamlit as st

from frontend.demo import scenarios
from scripts.run_inference import make_extractor
from src.agent.graph import build_graph, turn
from src.llm import LLMError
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
                "escalated": "Transmise à un conseiller", "pending": "En attente",
                "closed_changed": "Correction à faire sur le ticket ouvert"}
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


def training_details(adapter):
    if not adapter:
        return {}
    folder = Path(adapter).resolve()
    report = folder.parent / "training_report.json"
    try:
        details = json.loads(report.read_text(encoding="utf-8"))
        if Path(details["adapter"]).resolve() == folder:
            return details
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return {}


def start(model_dir, adapter):
    extractor = make_extractor("hybrid", model_dir, adapter) if model_dir or adapter else None
    st.session_state.graph = build_graph(extractor=extractor, bank=Banking())
    st.session_state.thread = uuid4().hex
    st.session_state.snapshot = {}
    st.session_state.demo_turns = []
    st.session_state.stage_history = []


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
    model_dir, adapter = environ.get("QWEN_MODEL_DIR"), environ.get("QWEN_ADAPTER_DIR")
    if "graph" not in st.session_state:
        try:
            start(model_dir, adapter)
        except (ValueError, LLMError) as error:
            st.error(str(error))
            st.stop()
    st.caption("Qwen 2.5 · Adaptateur PEFT" if model_dir and adapter else "Mode de développement par règles")
    if adapter:
        st.caption(f"Adaptateur sélectionné · {Path(adapter).name}")
    if st.button("Nouvelle conversation", use_container_width=True):
        start(model_dir, adapter)
        st.rerun()
    demos = scenarios()
    selection = st.selectbox("Scénario de démonstration", list(demos))
    if st.button("Démarrer le scénario", use_container_width=True):
        start(model_dir, adapter)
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
            metrics = state.get("model_metrics", {})
            if metrics.get("prompt_tokens") is not None:
                st.caption(f"Tokens Qwen · {metrics['prompt_tokens']} entrée · {metrics['completion_tokens']} sortie")
                if not metrics.get("valid_json"):
                    st.caption("Sortie Qwen invalide · déclaration contrôlée par les règles locales")
            training = training_details(adapter)
            if training:
                st.caption(f"Fine-tuning · {training['global_step']} étapes · {training['usable']} exemples · "
                           f"{training['trainable_parameters']:,} paramètres entraînables")
                loss = [{"Étape": row["step"], "Loss": row["loss"]}
                        for row in training.get("loss_history", []) if "loss" in row and "step" in row]
                if loss:
                    st.line_chart(loss, x="Étape", y="Loss")
            st.json({"status": state["status"], "fields": visible, "missing": state["missing"],
                     "reply": state["reply"]})
    else:
        st.write("Les informations collectées apparaîtront ici.")
