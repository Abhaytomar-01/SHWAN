
import json
import os
import time
import urllib.request
import urllib.error
import math
import re

from memory.service import (
    initialize_memory_store,
    get_memories,
    get_structured_memories,
    get_memories_without_embeddings,
    get_memory_history, authorize_user_write,
    save_memory, update_memory_metadata, delete_memory, purge_memory,
    update_memory_embedding, update_memory_with_history,
    save_memory_with_replacements,
    update_memory_statuses, purge_memories,
    update_memory_metadata_for_maintenance,
    update_memory_embedding_for_maintenance,
    soft_delete_memory, restore_memory, resolve_memory_conflict,
    get_projects, get_episodes, get_memory_links,
    purge_project, save_episode, save_episode_with_task_link, create_memory_link,
    update_project, retrieve_memories_unified,
    has_v3_schema,
)
from assistant.core import SHWANCore
from tools.policy import AutonomyMode
from tools.permissions import PermissionStatus
from assistant.note_commands import note_command
from assistant.model_router import (
    current_chat_model, managed_request, model_command, model_turn, routing_enabled, prepare_chat,
)
from assistant.development import (
    create_proposal, development_request, record_event, source_for_feedback,
)
from assistant.model_settings import get_chat_model
from assistant.voice import session as voice_session
from assistant.intelligence.ollama_client import OllamaClient
from assistant.intelligence.planner import is_opinion_request
from assistant import dialogue
from memory.v2.capture import should_propose, propose_facts, is_saved, recall, replaced_by
from memory.v2.control import (
    is_current, temporary_status, forget_target, finished_target, mentions, conflicts
)
from memory.v2.extraction import extract_facts
from memory.v2.statements import (
    ORIGIN_ATTRIBUTE, asks_naming_origin, is_origin_followup, naming_origin, origin_reply,
    relationship_answer, relationship_statement,
)
from memory.v2.retrieval import retrieve
from memory import tasks as task_list


# =====================================
# CONFIGURATION
# =====================================

CHAT_MODEL = get_chat_model()
EMBED_MODEL = os.environ.get("SHWAN_EMBED_MODEL", "nomic-embed-text")

OLLAMA_URL = "http://127.0.0.1:11434"

SIMILARITY_THRESHOLD = 0.35

ANSWER_MINIMUM_SIMILARITY = 0.75
ANSWER_MARGIN_THRESHOLD = 0.05

DUPLICATE_SIMILARITY_THRESHOLD = 0.88


SYSTEM_PROMPT = """
You are SHWAN, a personal AI assistant created by Abhay.
When asked who created you, say that Abhay created you.
Keep spoken replies concise and natural.

You communicate naturally in English, Hindi and Hinglish.

You should:
- Be helpful, friendly and conversational.
- Be accurate and honest.
- Never invent personal information.
- Never claim to remember something you were not given.
- Explain when you do not know something.
- Answer general questions naturally.
"""


# =====================================
# OLLAMA CONNECTION
# =====================================

def ollama_request(endpoint, payload):
    if routing_enabled() and endpoint in ("/api/chat", "/api/embed") and "model" in payload:
        payload = dict(payload)
        if endpoint == "/api/chat":
            payload["model"] = current_chat_model(payload["model"])
        payload["keep_alive"] = "2m"
        if endpoint == "/api/chat":
            payload = prepare_chat(payload)
        return managed_request(OLLAMA_URL, payload["model"],
                               lambda: _ollama_request_raw(endpoint, payload))
    return _ollama_request_raw(endpoint, payload)


def _ollama_request_raw(endpoint, payload):

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        f"{OLLAMA_URL}{endpoint}",
        data=data,
        headers={"Content-Type": "application/json"}
    )

    try:

        with urllib.request.urlopen(
            request,
            timeout=120
        ) as response:

            raw_response = response.read().decode("utf-8")

            if not raw_response.strip():

                raise RuntimeError(
                    f"Ollama returned an empty response from {endpoint}"
                )

            try:

                return json.loads(raw_response)

            except json.JSONDecodeError as error:

                raise RuntimeError(
                    f"Invalid JSON received from {endpoint}. "
                    f"Response: {raw_response[:500]}"
                ) from error

    except urllib.error.HTTPError as error:

        error_body = error.read().decode(
            "utf-8",
            errors="replace"
        )

        raise RuntimeError(
            f"Ollama HTTP error at {endpoint}: "
            f"{error.code} - {error_body}"
        ) from error


# =====================================
# EMBEDDING ENGINE
# =====================================

def generate_embedding(text, purpose="document"):

    if purpose == "query":
        formatted_text = f"search_query: {text}"

    elif purpose == "document":
        formatted_text = f"search_document: {text}"

    else:
        raise ValueError(
            "Purpose must be 'document' or 'query'."
        )

    result = ollama_request(
        "/api/embed",
        {
            "model": EMBED_MODEL,
            "input": formatted_text
        }
    )

    embeddings = result.get("embeddings")

    if not embeddings or not embeddings[0]:

        raise RuntimeError(
            "Ollama returned no embedding."
        )

    return embeddings[0]


def calculate_similarity(vector_a, vector_b):

    if len(vector_a) != len(vector_b):
        return 0

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(
        sum(a * a for a in vector_a)
    )

    magnitude_b = math.sqrt(
        sum(b * b for b in vector_b)
    )

    if magnitude_a == 0 or magnitude_b == 0:
        return 0

    return dot_product / (
        magnitude_a * magnitude_b
    )


# =====================================
# STRUCTURED MEMORY CLASSIFICATION
# =====================================

def classify_memory(content):

    lower_text = content.strip().lower()

    rules = [

        (
            "identity",
            [
                r"^my name is\b",
                r"^i am called\b",
                r"^i'm called\b"
            ]
        ),

        (
            "learning",
            [
                r"^i am learning\b",
                r"^i'm learning\b",
                r"^i have been learning\b",
                r"^i've been learning\b",
                r"^i study\b",
                r"^i am studying\b",
                r"^i'm studying\b"
            ]
        ),

        (
            "preference",
            [
                r"^i like\b",
                r"^i love\b",
                r"^i prefer\b",
                r"^i enjoy\b",
                r"^my favourite\b",
                r"^my favorite\b"
            ]
        ),

        (
            "goal",
            [
                r"^i want to\b",
                r"^i wish to\b",
                r"^my goal is\b",
                r"^i plan to\b",
                r"^i aim to\b",
                r"^i hope to\b"
            ]
        ),

        (
            "experience",
            [
                r"^i completed\b",
                r"^i have completed\b",
                r"^i've completed\b",
                r"^i finished\b",
                r"^i built\b",
                r"^i created\b",
                r"^i developed\b",
                r"^i made\b",
                r"^i worked on\b"
            ]
        ),

        (
            "possession",
            [
                r"^i own\b",
                r"^i have\b",
                r"^i use\b",
                r"^my laptop\b",
                r"^my phone\b",
                r"^my computer\b"
            ]
        ),

        (
            "activity",
            [
                r"^i am working\b",
                r"^i'm working\b",
                r"^i am playing\b",
                r"^i'm playing\b",
                r"^i play\b",
                r"^i go to\b",
                r"^i regularly\b"
            ]
        )

    ]

    for memory_type, patterns in rules:

        if any(
            re.search(pattern, lower_text)
            for pattern in patterns
        ):

            return memory_type

    return "general"


def extract_memory_subject(content, memory_type):

    text = content.strip()

    extraction_rules = {

        "identity": [
            r"^my name is\s+",
            r"^i am called\s+",
            r"^i'm called\s+"
        ],

        "learning": [
            r"^i am learning\s+",
            r"^i'm learning\s+",
            r"^i have been learning\s+",
            r"^i've been learning\s+",
            r"^i study\s+",
            r"^i am studying\s+",
            r"^i'm studying\s+"
        ],

        "preference": [
            r"^i like\s+",
            r"^i love\s+",
            r"^i prefer\s+",
            r"^i enjoy\s+",
            r"^my favourite\s+",
            r"^my favorite\s+"
        ],

        "goal": [
            r"^i want to\s+",
            r"^i wish to\s+",
            r"^my goal is to\s+",
            r"^my goal is\s+",
            r"^i plan to\s+",
            r"^i aim to\s+",
            r"^i hope to\s+"
        ],

        "experience": [
            r"^i have completed\s+",
            r"^i've completed\s+",
            r"^i completed\s+",
            r"^i finished\s+",
            r"^i built\s+",
            r"^i created\s+",
            r"^i developed\s+",
            r"^i made\s+",
            r"^i worked on\s+"
        ],

        "possession": [
            r"^i own\s+",
            r"^i have\s+",
            r"^i use\s+"
        ],

        "activity": [
            r"^i am working\s+",
            r"^i'm working\s+",
            r"^i am playing\s+",
            r"^i'm playing\s+",
            r"^i play\s+",
            r"^i go to\s+",
            r"^i regularly\s+"
        ]

    }

    for pattern in extraction_rules.get(memory_type, []):

        text, count = re.subn(
            pattern,
            "",
            text,
            count=1,
            flags=re.IGNORECASE
        )

        if count:
            break

    text = text.strip(" .,!?:;")

    if memory_type == "preference":

        text = re.sub(
            r"^programming language is\s+",
            "",
            text,
            flags=re.IGNORECASE
        )

        text = re.sub(
            r"^(?:game|movie|show|language|food) is\s+",
            "",
            text,
            flags=re.IGNORECASE
        )

    return text if text else "Not identified"


def get_memory_status(content, memory_type):

    lower_text = content.lower()

    if memory_type == "experience":

        return "completed"

    if memory_type in ("learning", "goal", "activity"):

        past_patterns = [
            r"\bi was\b",
            r"\bi used to\b",
            r"\bi stopped\b",
            r"\bi no longer\b",
            r"\bi completed\b",
            r"\bi finished\b"
        ]

        if any(
            re.search(pattern, lower_text)
            for pattern in past_patterns
        ):

            return "past"

        return "active"

    if memory_type in (
        "identity",
        "preference",
        "possession"
    ):

        return "current"

    return "unknown"


def structure_memory(content):

    memory_type = classify_memory(content)

    subject = extract_memory_subject(
        content,
        memory_type
    )

    status = get_memory_status(
        content,
        memory_type
    )

    return {

        "type": memory_type,
        "subject": subject,
        "status": status

    }


# =====================================
# PERSISTENT STRUCTURED MEMORY
# =====================================

def populate_missing_memory_metadata():

    memories = get_structured_memories()

    missing_count = 0

    for memory in memories:

        if all((
            memory["memory_type"],
            memory["subject"],
            memory["status"]
        )):
            continue

        structured = structure_memory(
            memory["content"]
        )

        updated = update_memory_metadata_for_maintenance(
            memory["id"],
            structured["type"],
            structured["subject"],
            structured["status"],
            reason="startup_metadata_backfill",
        )

        if updated:
            missing_count += 1

    return missing_count


def prepare_memory_metadata(content):

    structured = structure_memory(content)

    return (
        structured["type"],
        structured["subject"],
        structured["status"]
    )


# =====================================
# MEMORY ENGINE
# =====================================

def initialize_memory():
    initialize_memory_store()
    task_list.initialize_store()

    print("Checking existing memories...")

    missing_memories = get_memories_without_embeddings()

    if missing_memories:

        print(
            f"Generating embeddings for "
            f"{len(missing_memories)} memories..."
        )

        for memory_id, content in missing_memories:

            embedding = generate_embedding(
                content,
                purpose="document"
            )

            update_memory_embedding_for_maintenance(
                memory_id,
                embedding,
                reason="startup_embedding_backfill",
            )

            print(f"Memory {memory_id} processed.")

    else:

        print("All memories already have embeddings.")

    print("\nChecking structured memory metadata...")

    updated_count = populate_missing_memory_metadata()

    print(
        f"Structured metadata populated for "
        f"{updated_count} memories."
    )

    print("Memory initialization complete.")


def rebuild_all_memory_embeddings():

    memories = get_memories()

    if not memories:

        print("No memories found.")
        return

    print(
        f"Rebuilding embeddings for "
        f"{len(memories)} memories..."
    )

    for memory in memories:

        memory_id = memory[0]
        content = memory[2]

        embedding = generate_embedding(
            content,
            purpose="document"
        )

        update_memory_embedding_for_maintenance(
            memory_id,
            embedding,
            reason="operator_embedding_rebuild",
        )

        print(f"Memory {memory_id} updated.")

    print("All memory embeddings rebuilt successfully.")


def _is_non_sensitive_record(record):
    return str(record.get("sensitivity") or "normal").casefold() not in ("sensitive", "restricted")


def retrieve_relevant_memories(
    question,
    limit=5,
    threshold=SIMILARITY_THRESHOLD
):

    question_embedding = generate_embedding(
        question,
        purpose="query"
    )

    # Single read avoids double decryption and strictly excludes
    # non-current, sensitive, and restricted records.
    memories = [
        record for record in get_structured_memories()
        if is_current(record) and _is_non_sensitive_record(record)
    ]

    scored_memories = []

    for memory in memories:

        memory_id = memory["id"]
        category = memory["category"]
        content = memory["content"]
        created_at = memory["created_at"]
        embedding_data = memory.get("embedding")

        if not embedding_data:
            continue

        try:

            memory_embedding = json.loads(
                embedding_data
            )

            if not isinstance(memory_embedding, list):
                continue

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                for value in memory_embedding
            ):
                continue

            similarity = calculate_similarity(
                question_embedding,
                memory_embedding
            )

        except (
            ValueError,
            TypeError,
            json.JSONDecodeError
        ) as error:

            print(
                f"Warning: Could not process embedding "
                f"for memory {memory_id}: {error}"
            )

            continue

        scored_memories.append({

            "id": memory_id,
            "category": category,
            "content": content,
            "created_at": created_at,
            "similarity": similarity

        })

    scored_memories.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return [
        memory
        for memory in scored_memories
        if memory["similarity"] >= threshold
    ][:limit]


# =====================================
# STRUCTURED MEMORY DISPLAY
# =====================================

def display_structured_memory():

    memories = [m for m in get_structured_memories() if _is_non_sensitive_record(m)]

    if not memories:

        print("No memories saved.")
        return

    print("\n========== STRUCTURED MEMORY ==========")

    for memory in memories:

        print("\n---------------------------------------")

        print(f"ID: {memory['id']}")
        print(f"Database category: {memory['category']}")
        print(f"Type: {memory['memory_type']}")
        print(f"Subject: {memory['subject']}")
        print(f"Status: {memory['status']}")
        print(f"Original content: {memory['content']}")
        print(f"Created: {memory['created_at']}")

    print("\n=======================================")
    print("Metadata is stored persistently in the encrypted database.")


# =====================================
# MEMORY DISPLAY AND SEARCH
# =====================================

def display_memories():

    memories = [m for m in get_structured_memories() if _is_non_sensitive_record(m)]

    if not memories:

        print("No memories saved.")
        return

    print("\n--- SHWAN MEMORY ---")

    for memory in memories:

        print(f"\nID: {memory['id']}")
        print(f"Category: {memory['category']}")
        print(f"Content: {memory['content']}")
        print(f"Created: {memory['created_at']}")

    print("\n--------------------")


def search_memory_command(query):

    print("\nSearching personal memory...")

    results = retrieve_relevant_memories(
        query,
        limit=12
    )

    if not results:

        print("No semantically relevant memories found.")
        return

    print(
        f"\nFound {len(results)} relevant memories:"
    )

    for memory in results:

        print(f"\nID: {memory['id']}")
        print(f"Category: {memory['category']}")
        print(f"Content: {memory['content']}")

        print(
            f"Similarity: {memory['similarity']:.4f}"
        )


# =====================================
# LOCAL MEMORY ANSWER ENGINE
# =====================================

def normalize_memory_content(content):

    return " ".join(
        content.strip().lower().split()
    )


def remove_duplicate_memories(memories):

    unique_memories = []
    seen = set()

    for memory in memories:

        normalized = normalize_memory_content(
            memory["content"]
        )

        if normalized in seen:
            continue

        seen.add(normalized)
        unique_memories.append(memory)

    return unique_memories


def convert_first_person_to_second_person(content):

    text = content.strip()

    replacements = [

        (r"^My\b", "Your"),
        (r"^I'm\b", "You're"),
        (r"^I am\b", "You are"),
        (r"^I've\b", "You've"),
        (r"^I have\b", "You have"),
        (r"^I use\b", "You use"),
        (r"^I own\b", "You own"),
        (r"^I like\b", "You like"),
        (r"^I love\b", "You love"),
        (r"^I prefer\b", "You prefer"),
        (r"^I enjoy\b", "You enjoy"),
        (r"^I\b", "You")

    ]

    for pattern, replacement in replacements:

        updated_text, count = re.subn(
            pattern,
            replacement,
            text,
            count=1,
            flags=re.IGNORECASE
        )

        if count:

            text = updated_text
            break

    return text


def generate_local_memory_answer(question, *, semantic_memories=None, allowed_records=None):

    if semantic_memories is None:
        memories = retrieve_relevant_memories(
            question,
            limit=12,
            threshold=SIMILARITY_THRESHOLD
        )
    else:
        memories = list(semantic_memories)

    if not memories:

        return {
            "status": "not_found",
            "answer": None
        }

    base_records = current_records() if allowed_records is None else allowed_records
    allowed_ids = {
        record["id"]
        for record in _filter_project_records(question, base_records)
        if str(record.get("sensitivity") or "normal").casefold() not in ("sensitive", "restricted")
    }

    usable_memories = [

        memory
        for memory in memories

        if memory["category"] in RECALL_CATEGORIES
        and memory["id"] in allowed_ids

    ]

    if not usable_memories:

        return {
            "status": "not_found",
            "answer": None
        }

    unique_memories = remove_duplicate_memories(
        usable_memories
    )

    if not unique_memories:

        return {
            "status": "not_found",
            "answer": None
        }

    best_memory = unique_memories[0]

    best_score = best_memory["similarity"]

    if best_score < ANSWER_MINIMUM_SIMILARITY:

        return {
            "status": "uncertain",
            "answer": None
        }

    if len(unique_memories) > 1:

        second_score = unique_memories[1]["similarity"]

        score_difference = (
            best_score - second_score
        )

        if score_difference < ANSWER_MARGIN_THRESHOLD:

            return {
                "status": "ambiguous",
                "answer": None
            }

    answer = convert_first_person_to_second_person(
        best_memory["content"]
    )

    return {

        "status": "success",
        "answer": answer,
        "memory_id": best_memory["id"],
        "similarity": best_score

    }


def needs_personal_context(question):
    return bool(re.search(
        r"\b(i|i'm|my|me|mine|mera|meri|mujhe)\b", question, re.IGNORECASE
    ))


RECALL_CATEGORIES = ("personal", "general", "project")


def current_records():
    """Current, non-sensitive memories, with attribute and value filled in for older ones."""

    records = []

    for record in get_structured_memories():
        if not is_current(record) or not _is_non_sensitive_record(record) or record["category"] not in RECALL_CATEGORIES:
            continue
        if not record.get("attribute"):
            facts = extract_facts(record["content"] or "")
            if len(facts) == 1:
                record = {**record, "attribute": facts[0].attribute,
                          "value": facts[0].value}
        records.append(record)

    return records


def _is_project_record(record):
    return (
        record.get("category") == "project"
        or record.get("memory_type") == "project"
        or bool(record.get("project_id"))
    )


def _filter_project_records(question, records):
    """Deterministic cross-project isolation powered by resolve_project()."""
    from memory.v2.projects import resolve_project

    project_recs = [r for r in records if _is_project_record(r)]
    if not project_recs:
        return records
    candidates = [
        {
            "project_id": str(r["id"]),
            "name": r.get("value") or r.get("subject") or "",
            "subject": r.get("subject") or "",
        }
        for r in project_recs
    ]
    resolution = resolve_project(question, candidates)
    if resolution.status == "unique":
        allowed = set(resolution.project_ids)
        return [
            r for r in records
            if not _is_project_record(r) or str(r["id"]) in allowed
        ]
    if resolution.status == "overview":
        return records
    # non_project, unmatched specific project, or AMBIGUOUS query:
    # never leak unrelated or colliding project records.
    return [r for r in records if not _is_project_record(r)]


def _unified_memory_turn(question, limit=5, *, active_project_id=None, semantic_limit=12):
    """Single authoritative Memory 2.0 retrieval pass per conversational turn.

    Returns ``(context_lines, UnifiedRetrievalResult, allowed_records, semantic_items)``.
    Never falls back to independent legacy retrieval on error.
    """
    from memory.v2.retrieval import UnifiedRetrievalResult

    if not needs_personal_context(question):
        return [], UnifiedRetrievalResult(), [], []

    try:
        records = current_records()
    except Exception as error:
        print(f"[Memory lookup failed: {type(error).__name__}]")
        return [], UnifiedRetrievalResult(), [], []

    allowed_ids = {r.get("id") for r in records if r.get("id") is not None}
    try:
        episodes = get_episodes()
    except Exception:
        episodes = []
    try:
        projects = get_projects()
    except Exception:
        projects = []
    try:
        links = get_memory_links()
    except Exception:
        links = []

    semantic_items = []
    semantic_scores = {}
    try:
        for memory in retrieve_relevant_memories(question, limit=max(limit, semantic_limit)):
            if (
                memory.get("category") in RECALL_CATEGORIES
                and memory.get("id") in allowed_ids
            ):
                semantic_items.append(memory)
                sim = memory.get("similarity")
                if isinstance(sim, (int, float)) and not isinstance(sim, bool):
                    semantic_scores[("memory", str(memory["id"]))] = float(sim)
    except Exception as error:
        print(f"[Semantic lookup failed: {type(error).__name__}]")

    try:
        unified = retrieve_memories_unified(
            question,
            memories=records,
            episodes=episodes,
            projects=projects,
            links=links,
            semantic_scores=semantic_scores,
            active_project_id=active_project_id,
            sensitive_access_authorization=None,
            limit=limit,
            min_score=0.2,
        )
    except Exception as error:
        print(f"[Memory lookup failed: {type(error).__name__}]")
        return [], UnifiedRetrievalResult(), [], []

    if unified.clarification_needed or unified.conflict_detected:
        return [], unified, [], []

    lines = list(dict.fromkeys(hit.content for hit in unified.hits if hit.content))[:limit]
    return lines, unified, records, semantic_items


def get_unified_context_memories(question, limit=5, *, active_project_id=None):
    """Unified Memory 2.0 retrieval over semantic facts, episodes, and projects.

    Always runs with ``sensitive_access_authorization=None`` so sensitive and
    restricted records can never enter ordinary conversational LLM prompts.
    Returns ``(context_lines, UnifiedRetrievalResult)``.
    """
    lines, unified, _, _ = _unified_memory_turn(
        question, limit=limit, active_project_id=active_project_id
    )
    return lines, unified


def get_context_memories(question, limit=5):
    """A few relevant, current facts, only when the request is personal."""
    lines, _ = get_unified_context_memories(question, limit=limit)
    return lines


_DEFAULT_GET_CONTEXT_MEMORIES = get_context_memories
_DEFAULT_GET_UNIFIED_CONTEXT_MEMORIES = get_unified_context_memories
_DEFAULT_GENERATE_LOCAL_MEMORY_ANSWER = generate_local_memory_answer

CONFLICT_TTL_SECONDS = 300.0


def _clear_pending_memory_action(messages, *, action=None):
    """Clear pending memory action state (and associated conflict data)."""
    if not messages:
        return
    for entry in reversed(messages):
        if not isinstance(entry, dict):
            continue
        cur_action = entry.get("pending_memory_action")
        if cur_action is None and "pending_conflict" not in entry:
            continue
        if action is None or cur_action == action:
            entry.pop("pending_conflict", None)
            entry.pop("pending_memory_action", None)


def offer_task_episode_approval(proposal, *, source="typed"):
    """Ask the user before persisting a grounded task-outcome episode and its links.

    Uses ONE single-use grant and ONE atomic SQLite transaction so the episode
    and its task_run/project links either commit together or roll back cleanly.
    """
    if proposal is None:
        return None
    req = {**proposal.to_request_dict(), "atomic_links": True}
    grant = authorize_user_write(
        "save_episode_with_links",
        req,
        f"Save this task outcome to episodic memory? {proposal.summary}",
        spoken_prompt=f"Should I remember this outcome: {proposal.summary}",
        source=source,
    )
    if grant is None:
        return None
    try:
        res = save_episode_with_task_link(
            req["summary"],
            req["event_type"],
            source=req["source"],
            confidence=req["confidence"],
            sensitivity=req["sensitivity"],
            project_id=req["project_id"],
            task_run_id=req["task_run_id"],
            provenance=req["provenance"],
            dedup_key_basis=req["dedup_key_basis"],
            authorization=grant,
        )
        return res["episode_id"]
    except Exception as error:
        print(f"[Episode save failed: {type(error).__name__}]")
        return None


def _episode_is_completed_success(episode):
    """Strict outcome check via canonical classify_episode_outcome().

    Missing/malformed metadata NEVER implies success, and milestones remain
    distinct from completed tasks.
    """
    from memory.v2.episodes import classify_episode_outcome

    return classify_episode_outcome(episode) == "success"


def handle_memory_lifecycle(message, *, messages=None):
    """Handle natural-language Memory 2.0 lifecycle requests safely.

    Returns a reply string when handled, or None to fall through to normal flow.
    """
    from memory.v2.lifecycle import classify_lifecycle_intent
    from memory.v2.projects import resolve_project

    # Handle multi-turn pending conflict resolution (both text and voice).
    if messages and messages[-1].get("pending_memory_action") == "resolve_conflict":
        pending_conflict = messages[-1].get("pending_conflict")
        if not isinstance(pending_conflict, dict):
            _clear_pending_memory_action(messages, action="resolve_conflict")
            return "That conflict state was invalid and has been cleared. Please ask again."
        raw_options = pending_conflict.get("options")
        if not isinstance(raw_options, list):
            _clear_pending_memory_action(messages, action="resolve_conflict")
            return "That conflict state was invalid and has been cleared. Please ask again."
        options = [o for o in raw_options if isinstance(o, dict) and str(o.get("id", "")).isdigit()]
        valid_ids = list(dict.fromkeys(int(o["id"]) for o in options))
        if len(valid_ids) < 2:
            _clear_pending_memory_action(messages, action="resolve_conflict")
            return "That conflict state was incomplete and has been cleared. Please ask again."
        expires_at = pending_conflict.get("expires_at")
        if expires_at is not None:
            try:
                if time.monotonic() >= float(expires_at):
                    _clear_pending_memory_action(messages, action="resolve_conflict")
                    return "That conflict resolution request expired. Please ask again."
            except (TypeError, ValueError):
                _clear_pending_memory_action(messages, action="resolve_conflict")
                return "That conflict state was invalid and has been cleared. Please ask again."
        if re.fullmatch(r"\s*(?:cancel|never mind|stop|no)\s*[.!]?\s*", message or "", re.I):
            _clear_pending_memory_action(messages, action="resolve_conflict")
            return "Conflict resolution cancelled. Both memories remain unchanged."
        m_keep = re.fullmatch(r"\s*(?:keep|choose|use|pick|memory)?\s*(\d+)\s*[.!]?\s*", message or "", re.I)
        if m_keep:
            chosen = int(m_keep.group(1))
            if chosen not in valid_ids:
                return f"Memory {chosen} is not one of the conflicting options ({', '.join(str(i) for i in valid_ids)})."
            # Re-verify that all conflicting records are still current, non-sensitive,
            # and unmodified (stale-state check before authorization/mutation).
            try:
                live_by_id = {
                    r["id"]: r for r in get_structured_memories()
                    if _is_non_sensitive_record(r)
                }
            except Exception as error:
                _clear_pending_memory_action(messages, action="resolve_conflict")
                print(f"[Conflict verification failed: {type(error).__name__}]")
                return "Could not verify the conflict state safely. Nothing was changed."
            for opt in options:
                oid = int(opt["id"])
                live = live_by_id.get(oid)
                if live is None or not is_current(live):
                    _clear_pending_memory_action(messages, action="resolve_conflict")
                    return "That conflict is no longer current (already resolved or removed). Please ask again."
                expected_ver = opt.get("updated_at")
                live_ver = str(live.get("updated_at") or live.get("created_at") or "")
                if expected_ver and live_ver and live_ver != str(expected_ver):
                    _clear_pending_memory_action(messages, action="resolve_conflict")
                    return "That conflict is stale because one of the memories changed. Please ask again."

            sup_ids = tuple(i for i in valid_ids if i != chosen)
            req = {"keep_id": chosen, "supersede_ids": sup_ids}
            try:
                grant = authorize_user_write(
                    "resolve_memory_conflict",
                    req,
                    f"Keep memory [{chosen}] and mark {', '.join(str(i) for i in sup_ids)} as superseded?",
                    spoken_prompt=f"Should I keep memory {chosen} and mark the conflicting one as superseded?",
                    resource_id=chosen,
                )
            except Exception as error:
                _clear_pending_memory_action(messages, action="resolve_conflict")
                print(f"[Conflict authorization failed: {type(error).__name__}]")
                return "Could not authorize conflict resolution safely. Nothing was changed."
            if grant is None:
                _clear_pending_memory_action(messages, action="resolve_conflict")
                return "Conflict resolution cancelled. Nothing was changed."
            try:
                resolve_memory_conflict(chosen, sup_ids, authorization=grant)
            except Exception as error:
                _clear_pending_memory_action(messages, action="resolve_conflict")
                print(f"[Conflict resolution failed: {type(error).__name__}]")
                return "Could not resolve the conflict safely. Nothing was changed."
            # Clear pending state ONLY AFTER confirmed database commit.
            _clear_pending_memory_action(messages, action="resolve_conflict")
            return f"Resolved conflict: kept memory {chosen} and superseded {', '.join(str(i) for i in sup_ids)}."

    # Handle multi-turn pending memory correction confirmation/application.
    if messages and messages[-1].get("pending_memory_action") == "correct":
        match = re.fullmatch(r"\s*(\d+)\s*[:=-]\s*(.+?)\s*", message or "")
        if match:
            mid = int(match.group(1))
            new_text = match.group(2).strip()
            existing = next((r for r in get_structured_memories() if r["id"] == mid and _is_non_sensitive_record(r)), None)
            if existing is None:
                _clear_pending_memory_action(messages, action="correct")
                return f"I couldn't find an active non-sensitive memory with ID {mid}."
            emb = None
            try:
                emb = generate_embedding(new_text, purpose="document")
            except Exception:
                emb = []
            req = dict(
                memory_id=mid,
                new_category=existing["category"],
                new_content=new_text,
                new_embedding=emb or [],
                memory_type=existing.get("memory_type"),
                subject=existing.get("subject"),
                status="current",
            )
            grant = authorize_user_write(
                "update_memory_with_history",
                req,
                f"Update memory [{mid}] to: '{new_text}'?",
                resource_id=mid,
                strong=True,
            )
            if grant is None:
                _clear_pending_memory_action(messages, action="correct")
                return "Correction cancelled. Nothing was changed."
            try:
                update_memory_with_history(
                    mid, existing["category"], new_text, emb or [],
                    existing.get("memory_type"), existing.get("subject"), "current",
                    authorization=grant,
                )
            except Exception as error:
                _clear_pending_memory_action(messages, action="correct")
                print(f"[Correction failed: {type(error).__name__}]")
                return "Could not apply the correction safely. Nothing was changed."
            _clear_pending_memory_action(messages, action="correct")
            return f"Updated memory {mid}. Its previous version is preserved in history."
        if re.fullmatch(r"\s*(?:cancel|never mind|stop|no)\s*[.!]?\s*", message or "", re.I):
            _clear_pending_memory_action(messages, action="correct")
            return "Correction cancelled."

    intent = classify_lifecycle_intent(message)
    if intent is None:
        return None

    if intent.kind == "forget_ambiguous":
        return (
            "Which specific memory or project do you want me to forget? "
            "I won't delete anything without knowing the exact target."
        )

    if intent.kind == "archive_project":
        try:
            projects = get_projects(status="active")
        except Exception:
            projects = []
        if not intent.target:
            return "Which active project should I mark as archived? I won't archive anything without a specific name."
        resolution = resolve_project(intent.target, projects)
        if resolution.status == "ambiguous":
            names = ", ".join(resolution.candidate_names)
            return f"Multiple projects match ({names}). Which one should I archive?"
        if resolution.status != "unique":
            return f"I couldn't find an active project matching '{intent.target}'."
        pid = resolution.project_ids[0]
        label = resolution.candidate_names[0]
        grant = authorize_user_write(
            "update_project",
            {"project_id": pid, "status": "archived"},
            f"Archive project '{label}'? Its memories and history will be preserved.",
            spoken_prompt=f"Should I archive project {label}?",
            resource_id=pid,
        )
        if grant is None:
            return "Nothing was archived."
        update_project(pid, status="archived", authorization=grant)
        return f"Archived project '{label}'. Its memories and history are preserved."

    if intent.kind == "recall_last_task":
        try:
            eps = [
                e for e in get_episodes(limit=20)
                if e.get("event_type") == "task_outcome" and _is_non_sensitive_record(e)
            ]
        except Exception:
            eps = []
        if not eps:
            return "I don't have any saved task-outcome episodes yet."
        latest = eps[0]
        from memory.v2.episodes import classify_episode_outcome
        outcome = classify_episode_outcome(latest)
        return f"Last recorded task ({outcome}): {latest['summary']}"

    if intent.kind == "forget_project":
        try:
            projects = get_projects()
        except Exception:
            projects = []
        resolution = resolve_project(intent.target, projects)
        if resolution.status == "ambiguous":
            names = ", ".join(resolution.candidate_names)
            return f"Multiple projects match ({names}). Which project should I permanently delete?"
        if resolution.status != "unique":
            return f"I couldn't find a unique project matching '{intent.target}'. Nothing was deleted."
        pid = resolution.project_ids[0]
        label = resolution.candidate_names[0]
        req = {"project_id": pid, "cascade_memories": True, "cascade_episodes": True}
        grant = authorize_user_write(
            "purge_project",
            req,
            f"Permanently delete project '{label}' and all linked memories, episodes, and history?",
            resource_id=pid,
            strong=True,
        )
        if grant is None:
            return "Nothing was deleted."
        purge_project(pid, cascade_memories=True, cascade_episodes=True, authorization=grant)
        return f"Permanently deleted project '{label}' and its linked records."

    if intent.kind == "restore_memory":
        mid = int(intent.target)
        grant = authorize_user_write(
            "restore_memory",
            {"memory_id": mid},
            f"Restore memory [{mid}] back to active status?",
            spoken_prompt=f"Should I restore memory {mid}?",
            resource_id=mid,
        )
        if grant is None:
            return "Nothing was restored."
        try:
            restored = restore_memory(mid, authorization=grant)
        except Exception as error:
            print(f"[Restore failed: {type(error).__name__}]")
            return "Could not restore that memory."
        return f"Restored memory {mid}." if restored else f"Memory {mid} could not be restored (not found or already active)."

    if intent.kind == "soft_delete":
        matches = [
            r for r in get_structured_memories()
            if is_current(r) and _is_non_sensitive_record(r) and mentions(r, intent.target)
        ]
        if not matches:
            return "I found no matching active memory to archive."
        if len(matches) > 1:
            ids = ", ".join(str(r["id"]) for r in matches)
            return f"Multiple memories match ({ids}). Please specify which one to archive."
        mid = matches[0]["id"]
        grant = authorize_user_write(
            "soft_delete_memory",
            {"memory_id": mid},
            f"Soft-delete memory [{mid}] (history will be preserved)?",
            spoken_prompt=f"Should I archive memory {mid} while keeping its history?",
            resource_id=mid,
        )
        if grant is None:
            return "Nothing was archived."
        soft_delete_memory(mid, authorization=grant)
        return f"Archived memory {mid}. Its history is preserved."

    if intent.kind == "recall_decisions":
        try:
            eps = [
                e for e in get_episodes()
                if e.get("event_type") == "decision" and _is_non_sensitive_record(e)
            ]
        except Exception:
            eps = []
        if not eps:
            return "I don't have any saved decision episodes yet."
        return "Saved decisions: " + "; ".join(e["summary"] for e in eps[:5])

    if intent.kind == "recall_completed":
        try:
            from memory.v2.episodes import classify_episode_outcome

            raw_eps = [
                e for e in get_episodes()
                if e.get("event_type") in ("milestone", "task_outcome", "outcome")
                and _is_non_sensitive_record(e)
            ]
            completed = [e for e in raw_eps if classify_episode_outcome(e) == "success"]
            milestones = [e for e in raw_eps if classify_episode_outcome(e) == "milestone"]
        except Exception:
            completed, milestones = [], []
        if not completed and not milestones:
            return "I don't have any saved completed-outcome episodes yet."
        parts = []
        if completed:
            parts.append("Completed tasks: " + "; ".join(e["summary"] for e in completed[:5]))
        if milestones:
            parts.append("Milestones (progress only): " + "; ".join(e["summary"] for e in milestones[:5]))
        return " | ".join(parts)

    if intent.kind == "recall_project":
        lines, unified = get_unified_context_memories(message, limit=5)
        if unified.clarification_needed:
            names = ", ".join(unified.ambiguous_projects)
            return f"I have multiple matching projects ({names}). Which one do you mean?"
        if not lines:
            return f"I don't have any saved memories for '{intent.target}' yet."
        return "Here is what I remember: " + "; ".join(lines)

    if intent.kind in ("outdated", "correct"):
        reply = (
            "Which specific memory should I update or mark as outdated? "
            "Reply with '<id>: <corrected text>' (or say 'cancel'). "
            "I won't overwrite any saved fact without your confirmation."
        )
        if messages is not None:
            messages.append({"role": "user", "content": message})
            messages.append({"role": "assistant", "content": reply, "pending_memory_action": "correct"})
        return reply

    return None


def control_memories(message):
    """Handle 'forget ...' and 'I finished learning ...'."""

    target = forget_target(message)
    finished = finished_target(message)

    if target is None and finished is None:
        return False

    records = get_structured_memories()

    if finished:
        matches = [
            r for r in records
            if r.get("attribute") == "learning" and is_current(r)
            and mentions(r, finished)
        ]
    else:
        matches = [r for r in records if mentions(r, target)]

    if not matches:
        print("\nSHWAN: I found no matching memory. Use /structured to check.")
        return True

    for record in matches:
        print(f"- [{record['id']}] {record['content']}")

    if finished:
        updates = tuple((record["id"], "past") for record in matches)
        grant = authorize_user_write(
            "update_memory_statuses", {"updates": updates},
            "Mark the matching learning memories as finished?",
            spoken_prompt="Should I mark the matching learning memories as finished?",
        )
        if grant is not None:
            update_memory_statuses(updates, authorization=grant)
            print("SHWAN: Marked as past.")
        return True

    memory_ids = tuple(record["id"] for record in matches)
    grant = authorize_user_write(
        "purge_memories", {"memory_ids": memory_ids},
        "Permanently delete the matching memories and their history?",
        spoken_prompt="Should I permanently delete the matching memories and their history?",
        strong=True,
    )
    if grant is not None:
        purge_memories(memory_ids, authorization=grant)
        print("SHWAN: Deleted.")
    else:
        print("SHWAN: Nothing was deleted.")

    return True


# Proposals the user rejected in this session are not offered again.
rejected_proposals = set()


def capture_memories(message, *, client=None, allow_standalone_client=True):
    """Propose facts. Save or replace only what the user approves.

    Normal SHWAN turns pass ``core.ollama_client`` with
    ``allow_standalone_client=False`` so model routing cannot be bypassed.
    Standalone callers may omit ``client`` to use the local-only OllamaClient.
    """

    if not should_propose(message):
        return False

    if client is not None:
        model_client = client
    elif allow_standalone_client:
        model_client = OllamaClient(model=CHAT_MODEL)
    else:
        return False
    try:
        facts = propose_facts(model_client, message)
    except Exception as error:
        print(f"[Memory proposal failed: {type(error).__name__}]")
        return False

    saved = False

    for fact in facts:
        key = (fact["attribute"], fact["value"].casefold())

        try:
            records = current_records()

            if key in rejected_proposals or is_saved(fact, records):
                continue

            status = (
                temporary_status(message)
                if fact["type"] == "temporary" else "current"
            )

            try:
                embedding = generate_embedding(fact["quote"], purpose="document")
            except Exception:
                embedding = None

            to_replace = conflicts(fact, records)
            if not to_replace:
                to_replace = replaced_by(fact, records, message)
            replace_ids = tuple(record["id"] for record in to_replace)
            request = dict(category="personal", content=fact["quote"],
                           embedding=embedding, memory_type=fact["type"],
                           subject=fact["value"], status=status,
                           attribute=fact["attribute"], value=fact["value"],
                           source="user_chat")
            if replace_ids:
                request["replace_ids"] = replace_ids
                old_values = ", ".join(
                    str(record.get("value") or record.get("content") or "")
                    for record in to_replace
                )
                question = (f"Save {fact['attribute']}: {fact['value']} and mark "
                            f"these prior facts as no longer current: {old_values}?")
            else:
                question = f"Remember this? {fact['attribute']}: {fact['value']}"
            operation = "save_memory_with_replacements" if replace_ids else "save_memory"
            grant = authorize_user_write(
                operation, request, question,
                spoken_prompt=question,
                source="voice_or_typed_user_approval",
            )
            if grant is None:
                rejected_proposals.add(key)
                print("Not saved.")
                continue
            if replace_ids:
                save_memory_with_replacements(
                    "personal", fact["quote"], embedding=embedding,
                    memory_type=fact["type"], subject=fact["value"], status=status,
                    attribute=fact["attribute"], value=fact["value"],
                    source="user_chat", replace_ids=replace_ids, authorization=grant,
                )
            else:
                save_memory(
                    "personal", fact["quote"], embedding=embedding,
                    memory_type=fact["type"], subject=fact["value"], status=status,
                    attribute=fact["attribute"], value=fact["value"],
                    source="user_chat", authorization=grant,
                )
            saved = True
            print("Saved.")

        except Exception as error:
            print(f"Could not save: {type(error).__name__}")

    return saved


def answer_from_facts(question, *, records=None):
    """Return a reply built from stored attributes, or None.

    When called from ``_handle_message()``, ``records`` comes strictly from the
    single authoritative unified retrieval pass (no redundant DB query).
    """

    try:
        source_records = current_records() if records is None else records
        matches = recall(question, source_records)
    except Exception as error:
        print(f"[Memory lookup failed: {type(error).__name__}]")
        return None

    # Avoid cross-project leakage when the user asks about a specific project.
    if matches and not re.search(r"\b(about me|remember about|know about me)\b", question.casefold()):
        matches = _filter_project_records(question, matches)

    is_name_question = bool(re.fullmatch(
        r"\s*(?:what(?:'s| is) my name|who am i|do you (?:know|remember) my name)[?.!\s]*",
        question.casefold().replace("’", "'")
    ))
    if is_name_question:
        names = list(dict.fromkeys(
            r["value"] for r in matches if r.get("attribute") == "name" and r.get("value")
        ))
        if len(names) == 1:
            return f"Your name is {names[0]}."
        if len(names) > 1:
            return "I have more than one saved name. Please check /structured."
        return ("I don't have a saved name in this SHWAN memory yet. "
                "Say or type 'My name is ...' and approve saving it.")

    if not matches:
        return None

    facts = "; ".join(f"{r['attribute']}: {r['value']}" for r in matches)

    return f"Here is what you told me. {facts}."


_DEFAULT_ANSWER_FROM_FACTS = answer_from_facts


# =====================================
# DUPLICATE MEMORY DETECTION
# =====================================

def find_potential_duplicate_memories(
    content,
    new_embedding,
    threshold=DUPLICATE_SIMILARITY_THRESHOLD
):

    normalized_content = normalize_memory_content(content)

    memories = get_memories()

    potential_duplicates = []

    for memory in memories:

        memory_id, category, existing_content, created_at, embedding_data = memory

        normalized_existing = normalize_memory_content(
            existing_content
        )

        if normalized_content == normalized_existing:

            potential_duplicates.append({

                "id": memory_id,
                "category": category,
                "content": existing_content,
                "similarity": 1.0,
                "exact": True

            })

            continue

        if not embedding_data:
            continue

        try:

            existing_embedding = json.loads(
                embedding_data
            )

            if not isinstance(existing_embedding, list):
                continue

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                for value in existing_embedding
            ):
                continue

            similarity = calculate_similarity(
                new_embedding,
                existing_embedding
            )

            if similarity >= threshold:

                potential_duplicates.append({

                    "id": memory_id,
                    "category": category,
                    "content": existing_content,
                    "similarity": similarity,
                    "exact": False

                })

        except (
            ValueError,
            TypeError,
            json.JSONDecodeError
        ):

            continue

    potential_duplicates.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return potential_duplicates[:5]


# =====================================
# MEMORY UPDATE AND HISTORY INTERFACE
# =====================================

def handle_memory_update(
    new_content,
    new_embedding,
    duplicates
):

    if not duplicates:
        return "save"

    print("\nSHWAN: I found potentially related memories.")

    for memory in duplicates:

        print("\n----------------------------")
        print(f"Memory ID: {memory['id']}")
        print(f"Existing memory: {memory['content']}")

        if memory["exact"]:

            print("Match: Exact duplicate")

        else:

            print(
                f"Similarity: {memory['similarity']:.4f}"
            )

    exact_matches = [
        memory
        for memory in duplicates
        if memory["exact"]
    ]

    if exact_matches:

        print(
            "\nSHWAN: This exact memory is already saved."
        )

        print(
            "No additional copy was created."
        )

        return "cancel"

    print("\nWhat would you like to do?")
    print("u <id>  Update an existing memory")
    print("k       Keep both memories")
    print("c       Cancel")

    choice = input("\nYour choice: ").strip().lower()

    if choice in ("k", "keep"):
        return "save"

    if choice in ("c", "cancel"):
        return "cancel"

    update_match = re.fullmatch(
        r"u\s+(\d+)",
        choice
    )

    if update_match:

        selected_id = int(
            update_match.group(1)
        )

        selected_memory = next(
            (
                memory
                for memory in duplicates
                if memory["id"] == selected_id
            ),
            None
        )

        if selected_memory is None:

            print(
                "SHWAN: That ID is not in the suggested memories."
            )

            return "cancel"

        print("\nExisting memory:")
        print(selected_memory["content"])

        print("\nNew memory:")
        print(new_content)

        memory_type, subject, status = prepare_memory_metadata(
            new_content
        )

        request = dict(memory_id=selected_id,
                       new_category=selected_memory["category"],
                       new_content=new_content, new_embedding=new_embedding,
                       memory_type=memory_type, subject=subject, status=status)
        grant = authorize_user_write(
            "update_memory_with_history", request,
            "Confirm replacing the selected memory with the new text shown above?",
            resource_id=selected_id, strong=True, source="memory_correction",
        )
        if grant is None:
            print("SHWAN: Update cancelled.")
            return "cancel"

        updated = update_memory_with_history(
            selected_id,
            selected_memory["category"],
            new_content,
            new_embedding,
            memory_type,
            subject,
            status,
            authorization=grant,
        )

        if updated:

            print(
                f"\nSHWAN: Memory {selected_id} updated."
            )

            print(
                "The previous version and metadata were preserved in history."
            )

            return "updated"

        print(
            "SHWAN: Could not update that memory."
        )

        return "cancel"

    print("SHWAN: Invalid choice. No memory was changed.")

    return "cancel"


def display_memory_history(memory_id):

    def _entry_is_non_sensitive(entry):
        if "old_sensitivity" not in entry and "new_sensitivity" not in entry:
            return True
        old_s = entry.get("old_sensitivity")
        new_s = entry.get("new_sensitivity")
        return (
            isinstance(old_s, str) and old_s.strip().casefold() in ("normal", "low")
            and isinstance(new_s, str) and new_s.strip().casefold() in ("normal", "low")
        )

    history = [
        entry for entry in get_memory_history(memory_id)
        if _entry_is_non_sensitive(entry)
    ]

    if not history:

        print(
            f"No update history found for memory {memory_id}."
        )

        return

    print(
        f"\n--- HISTORY FOR MEMORY {memory_id} ---"
    )

    for entry in history:

        print("\n----------------------------")
        print(f"History ID: {entry['history_id']}")
        print(f"Changed: {entry['changed_at']}")

        print(
            f"Previous memory: {entry['old_content']}"
        )

        print(
            f"Updated memory: {entry['new_content']}"
        )

        print(
            f"Previous type: {entry['old_memory_type']}"
        )

        print(
            f"Updated type: {entry['new_memory_type']}"
        )

        print(
            f"Previous subject: {entry['old_subject']}"
        )

        print(
            f"Updated subject: {entry['new_subject']}"
        )

        print(
            f"Previous status: {entry['old_status']}"
        )

        print(
            f"Updated status: {entry['new_status']}"
        )

    print("\n----------------------------")


# =====================================
# INTENT CLASSIFICATION
# =====================================

def is_personal_memory_question(question):

    text = question.lower().strip()

    personal_patterns = [

        r"\bmy\b",
        r"\bmine\b",
        r"\bdo you remember\b",
        r"\bwhat do you know about me\b",
        r"\bwhat did i tell you\b",
        r"\bwho am i\b",
        r"\babout me\b",
        r"\bwhat have i told you\b"

    ]

    return any(
        re.search(pattern, text)
        for pattern in personal_patterns
    )


# =====================================
# INTELLIGENCE ENGINE
# =====================================

def ask_ai(messages):

    start_time = time.time()

    result = ollama_request(
        "/api/chat",
        {
            "model": CHAT_MODEL,
            "messages": messages,
            "stream": False
        }
    )

    elapsed = time.time() - start_time

    message = result.get("message")

    if not message or "content" not in message:

        raise RuntimeError(
            "Ollama chat response did not contain message content."
        )

    print(
        f"\n[Response time: {elapsed:.2f}s]"
    )

    return message["content"]


# =====================================
# USER INTERFACE
# =====================================

def print_help():

    print("""
SHWAN COMMANDS

remember: <information>  Save or update a memory
/time                    Get the current local date and time
/memory                  Display saved memories
/structured              Display persistent structured memories
/search <query>          Search memories semantically
/history <id>            Display previous versions of a memory
/delete <id>             Delete a memory
/autonomy                Show autonomy mode
/autonomy <mode>         Change mode after strong confirmation
/model                   Show model routing
/model use auto|fast|heavy|code  Select a route
/model unload fast|heavy|code|all  Unload a model
/develop <feedback>      Draft a review-only development proposal
/voice                   Hands-free voice mode
/ptt                     Push-to-talk voice mode
/help                    Display commands
/exit                    Exit SHWAN
""")


# =====================================
# ONE MESSAGE, TYPED OR SPOKEN
# =====================================

def _apple_note_command(text: str):
    """Recognise an explicit Apple Notes write request.

    Returns (title, body) where body may be None if no content was supplied.
    Returns None when the text is not an Apple Notes command.

    Does NOT match TextEdit / notepad commands — those go through note_command().
    Does NOT match mere app-open commands like "Open Notes".
    """
    t = text.strip()
    # Patterns that clearly target Apple Notes with content to write.
    patterns = [
        # "write in Notes: ..." / "create a note in Notes saying ..."
        r"(?:write|add|put|type|create\s+a?\s*note(?:\s+in(?:\s+apple)?\s+notes)?)\s+"
        r"(?:in(?:\s+apple)?\s+notes[,:]?\s*|(?:a\s+)?note\s+(?:in\s+(?:apple\s+)?notes\s+)?(?:saying|that\s+says|with\s+(?:the\s+)?(?:text|content))[,:]?\s*)"
        r"(.+)",
        # "note saying ..." / "make a note: ..."
        r"(?:(?:make|create|add)\s+a\s+note(?:\s+in\s+(?:apple\s+)?notes)?[,:]?\s+(?:saying|that\s+says|with\s+(?:the\s+)?(?:text|content))[,:]?\s*)(.+)",
        # "in Notes write ..."
        r"in\s+(?:apple\s+)?notes[,.]?\s+(?:write|type|add|put)\s+(.+)",
    ]
    import re as _re
    for p in patterns:
        m = _re.search(p, t, _re.I | _re.S)
        if m:
            body = m.group(1).strip().strip('"\'')
            if not body:
                return ("Note", None)
            # Use first sentence or 60 chars as title.
            first = _re.split(r'[.!?\n]', body)[0][:60].strip()
            title = first if first else "Note"
            return (title, body)
    return None


def handle_message(core, messages, user_input, *, reply_language=None, source="text"):
    try:
        command = model_command(user_input)
    except Exception as error:
        return f"Could not manage models: {type(error).__name__}: {error}"
    if command is not None:
        return command
    with model_turn(user_input):
        return _handle_message(
            core, messages, user_input, reply_language=reply_language, source=source
        )


def _handle_message(core, messages, user_input, *, reply_language=None, source="text"):
    """Process one user turn through every route.

    Every route records exactly one user message and one assistant message
    to `messages` before returning, using `_record` below.  Direct-return
    shortcuts that previously skipped history are fixed here.
    """

    # ------------------------------------------------------------------
    # History helpers — exactly one write per turn
    # ------------------------------------------------------------------

    def _record(reply: str) -> str:
        """Append user+assistant to history and return the reply."""
        messages.extend([
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": reply},
        ])
        return reply

    # Alias used by the relationship/origin paths that already existed.
    remember_origin_exchange = _record

    def converse() -> str:
        try:
            reply = dialogue.answer(core.ollama_client, messages, user_input,
                                    reply_language=reply_language)
        except Exception:
            reply = "I couldn't reach the conversation model just now."
        return _record(reply)

    # ------------------------------------------------------------------
    # Acknowledgement shortcut — "thanks", "okay", "bye", etc.
    # Handled before memory/embedding to avoid unnecessary model calls.
    # ------------------------------------------------------------------
    _ACK = re.compile(
        r"^\s*(?:thank(?:s| you(?:\s+so\s+much)?)|"
        r"(?:ok(?:ay)?|got\s+it|alright|cool|great|perfect|noted|understood|sure)[.!]?|"
        r"bye(?:\s+bye)?[.!]?|goodbye[.!]?|"
        r"(?:ok(?:ay)?|great|cool)\s*,?\s*thanks?[.!]?)\s*$",
        re.I,
    )
    if _ACK.match(user_input):
        return converse()

    # ------------------------------------------------------------------
    # "What did I just ask you?" — answer from history, never echo
    # ------------------------------------------------------------------
    if re.fullmatch(
        r"\s*what\s+did\s+i\s+(?:just\s+)?(?:ask|say|tell)\s+(?:you)?\s*[?.!]*\s*",
        user_input, re.I,
    ):
        last_user = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            None,
        )
        if last_user:
            reply = f'You just asked: "{last_user}"'
        else:
            reply = "I don't have a previous message in this session."
        return _record(reply)

    # ------------------------------------------------------------------
    # Opinion and correction — straight to dialogue model
    # ------------------------------------------------------------------
    if is_opinion_request(user_input) or dialogue.is_correction(user_input):
        return converse()

    # ------------------------------------------------------------------
    # Pending confirmation / clarification follow-up
    # ------------------------------------------------------------------
    previous = messages[-1] if messages and messages[-1].get("role") == "assistant" else {}
    pending_request = previous.get("pending_request")
    if pending_request:
        cancel_words = {"cancel", "never mind", "nevermind", "no", "nope",
                        "don't", "dont", "stop", "abort", "no cancel it",
                        "no, cancel it", "cancel it", "please cancel",
                        "don't do it", "do not do it"}
        normalized = re.sub(r"[,.]", "", user_input.strip().casefold())
        if normalized in cancel_words or re.fullmatch(
            r"(?:no[,.]?\s+)?(?:please\s+)?cancel(?:\s+it)?[.!?]*", normalized, re.I
        ):
            return _record("Okay, I cancelled that request.")
        combined = f"Original request: {pending_request}\nClarification: {user_input}"
        completed = previous.get("completed_steps") or []
        if completed:
            combined += ("\nAlready completed steps, do not repeat: "
                         + json.dumps(completed, ensure_ascii=False, default=str)[:3000])
        history = messages + [{"role": "user", "content": combined}]
        result = core.process_message(combined, history, get_context_memories(pending_request),
                                      reply_language=reply_language)
        messages.append({"role": "user", "content": user_input})
        reply = result.message
        entry = {"role": "assistant", "content": reply}
        if result.kind == "question":
            entry["pending_request"] = pending_request
            entry["completed_steps"] = completed + list(getattr(result, "execution_records", []))
        messages.append(entry)
        return reply

    # ------------------------------------------------------------------
    # Suggested-step follow-up
    # ------------------------------------------------------------------
    suggestion = previous.get("suggested_step")
    if suggestion and re.fullmatch(r"\s*(?:yes|okay|ok|go ahead|do it)[.!\s]*", user_input, re.I):
        request = f"Help me carry out this suggested next step: {suggestion}"
        history = messages + [{"role": "user", "content": request}]
        result = core.process_message(request, history, get_context_memories(request),
                                      reply_language=reply_language)
        messages.append({"role": "user", "content": user_input})
        entry = {"role": "assistant", "content": result.message}
        if result.kind == "question":
            entry["pending_request"] = request
            entry["completed_steps"] = list(getattr(result, "execution_records", []))
        messages.append(entry)
        return result.message

    # ------------------------------------------------------------------
    # Resume interrupted / pending Intelligence 2.0 task
    # ------------------------------------------------------------------
    if core is not None and re.fullmatch(
        r"\s*(?:resume|continue)(?:\s+(?:the|my|last|interrupted))?\s+task[?.!\s]*|"
        r"\s*pick\s+up\s+where\s+we\s+left\s+off[?.!\s]*",
        user_input, re.I,
    ):
        resumed = core.resume_task(reply_language=reply_language)
        return _record(resumed.message)

    # ------------------------------------------------------------------
    # Task list commands
    # ------------------------------------------------------------------
    task_reply = task_list.handle_command(user_input)
    if task_reply is not None:
        return _record(task_reply)

    # ------------------------------------------------------------------
    # Capability listing
    # ------------------------------------------------------------------
    if re.fullmatch(r"\s*(?:what can you do|what are your (?:abilities|tools)|list your tools)[?.!\s]*",
                    user_input, re.I):
        tools = core.registry.list_tools()
        descriptions = [f"{tool.name}: {tool.description}" for tool in tools]
        descriptions.append("Manage your task list with add a task, what's left, and I finished")
        return _record("I can " + "; ".join(descriptions) + ".")

    # ------------------------------------------------------------------
    # "What should I do next?" suggestion
    # ------------------------------------------------------------------
    if re.fullmatch(r"\s*what should i do (?:now|next)[?.!\s]*", user_input, re.I):
        tasks = task_list.list_tasks("pending")
        goals = [r["value"] or r["content"] for r in current_records()
                 if (r.get("attribute") == "goal" or r.get("memory_type") == "goal")
                 and (r.get("value") or r.get("content"))]
        if not tasks and not goals:
            return _record("You have no pending tasks or saved goals to suggest from.")
        context = {"pending_tasks": [{"id": t["id"], "text": t["text"]} for t in tasks],
                   "goals": goals}
        prompt = [
            {"role": "system", "content": "Suggest exactly one practical next step in one short sentence. "
             "Use the supplied tasks and goals as data. Do not perform any action."},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ]
        try:
            step = core.ollama_client.chat_text(prompt).strip().splitlines()[0][:500]
        except Exception:
            step = f"Work on task {tasks[0]['id']}: {tasks[0]['text']}" if tasks else f"Work toward {goals[0]}"
        reply = f"Suggested next step. {step} Would you like me to help with it?"
        _record(reply)
        messages[-1]["suggested_step"] = step
        return reply

    # ------------------------------------------------------------------
    # TextEdit / notepad note commands
    # ------------------------------------------------------------------
    note = note_command(user_input)
    if (note is None and messages and messages[-1].get("role") == "assistant"
            and messages[-1].get("content") == "What should I write in TextEdit?"):
        note = ("write_note", {"text": user_input})
    if note:
        tool_name, arguments = note
        if tool_name == "need_text":
            return _record("What should I write in TextEdit?")
        tool = core.registry.get(tool_name)
        if tool is None:
            return _record("I couldn't find that tool.")
        decision = core.permission_manager.evaluate(tool.permission_level, tool.risk,
                                                    operation=tool_name)
        grant = (None if decision.status == PermissionStatus.ALLOWED else
                 core.action_engine.request_approval(tool_name, arguments))
        if decision.status != PermissionStatus.ALLOWED and grant is None:
            return _record("The action was not authorised, so I did not execute it.")
        result = core.action_engine.execute(tool_name, arguments, approval_grant=grant)
        if result.success:
            reply = ("Created a new TextEdit document."
                     if tool_name in ("write_note", "write_textedit_document")
                     else "Opened TextEdit.")
        else:
            reply = result.message or "The action could not be completed."
        return _record(reply)

    # ------------------------------------------------------------------
    # Apple Notes explicit commands
    # "Write in Notes: ...", "Create a note saying ...", etc.
    # ------------------------------------------------------------------
    apple_note = _apple_note_command(user_input)
    if apple_note:
        title, body = apple_note
        if body is None:
            return _record("What would you like me to write in Apple Notes?")
        tool_name = "create_apple_note"
        arguments = {"title": title or "Note", "body": body}
        tool = core.registry.get(tool_name)
        if tool is None:
            return _record("Apple Notes integration is not available.")
        decision = core.permission_manager.evaluate(tool.permission_level, tool.risk,
                                                    operation=tool_name)
        grant = (None if decision.status == PermissionStatus.ALLOWED else
                 core.action_engine.request_approval(tool_name, arguments))
        if decision.status != PermissionStatus.ALLOWED and grant is None:
            return _record("The action was not authorised, so I did not create the note.")
        result = core.action_engine.execute(tool_name, arguments, approval_grant=grant)
        if result.success:
            data = result.data or {}
            verified = data.get("verified", True)
            note_title = title or "Note"
            if verified:
                reply = f'Created a note in Apple Notes titled "{note_title}".'
            else:
                reply = (
                    f'I sent the create command to Apple Notes for "{note_title}". '
                    f"The command completed without error, but I cannot independently "
                    f"verify the note exists."
                )
        else:
            reply = result.message or "I could not create the note in Apple Notes."
        return _record(reply)

    # ------------------------------------------------------------------
    # Relationship questions and declarations
    # ------------------------------------------------------------------
    if re.search(
        r"\b(?:girlfriend|boyfriend|partner|wife|husband|who (?:is|was))\b",
        user_input.replace("’", "'"), re.I,
    ):
        try:
            relationship_reply = relationship_answer(user_input, current_records())
            if relationship_reply is not None:
                return remember_origin_exchange(relationship_reply)
        except Exception as error:
            print(f"[Relationship lookup failed: {type(error).__name__}]")

    relationship = relationship_statement(user_input)
    if relationship:
        kind, name = relationship
        attribute = f"{kind} name"
        try:
            existing = [r for r in current_records() if r.get("attribute") == attribute]
            if any((r.get("value") or "").casefold() == name.casefold() for r in existing):
                return remember_origin_exchange(f"I already remember your {kind}'s name.")
            if existing:
                return _record(f"I have a different name saved for your {kind}. Please review /structured.")
            request = dict(category="personal", content=user_input, embedding=None,
                           memory_type="personal", subject=kind, status="current",
                           attribute=attribute, value=name, source="user_chat")
            grant = authorize_user_write(
                "save_memory", request, f"Remember this? {attribute}: {name}",
                spoken_prompt=f"Should I remember your {kind}'s name, {name}?",
                source="relationship_capture",
            )
            if grant is None:
                return _record("Okay, I won't save it.")
            save_memory(
                "personal", user_input, embedding=None, memory_type="personal",
                subject=kind, status="current", attribute=attribute, value=name,
                source="user_chat", authorization=grant,
            )
            return remember_origin_exchange(f"I'll remember your {kind}'s name is {name}.")
        except Exception as error:
            print(f"[Relationship detail could not be saved: {type(error).__name__}]")
            return _record("I couldn't save that relationship detail.")

    # ------------------------------------------------------------------
    # Naming origin
    # ------------------------------------------------------------------
    origin = naming_origin(user_input)
    if origin:
        try:
            existing = [r for r in current_records() if r.get("attribute") == ORIGIN_ATTRIBUTE]
            if any((r.get("value") or "").casefold() == origin.casefold() for r in existing):
                return remember_origin_exchange("I already remember that naming detail.")
            if existing:
                return _record("I have a different naming detail saved. Please review it in /structured.")
            request = dict(category="general", content=f"I named you {origin}",
                           embedding=None, memory_type="personal", subject="SHWAN",
                           status="current", attribute=ORIGIN_ATTRIBUTE,
                           value=origin, source="user_chat")
            grant = authorize_user_write(
                "save_memory", request, f"Remember this about my name? {origin}",
                spoken_prompt=f"Should I save this story about my name: {origin}?",
                source="naming_origin_capture",
            )
            if grant is None:
                return _record("Okay, I won't save it.")
            save_memory(
                "general", f"I named you {origin}", embedding=None,
                memory_type="personal", subject="SHWAN", status="current",
                attribute=ORIGIN_ATTRIBUTE, value=origin, source="user_chat",
                authorization=grant,
            )
            return remember_origin_exchange("I'll remember that detail about my name.")
        except Exception as error:
            print(f"[Naming detail could not be saved: {type(error).__name__}]")
            return _record("I couldn't save that naming detail.")

    if asks_naming_origin(user_input) or is_origin_followup(user_input, messages):
        try:
            records = [r for r in current_records() if r.get("attribute") == ORIGIN_ATTRIBUTE]
        except Exception as error:
            print(f"[Naming detail lookup failed: {type(error).__name__}]")
            return _record("I couldn't check my saved naming details.")
        if len(records) == 1:
            return remember_origin_exchange(origin_reply(records[0]["value"]))
        if len(records) > 1:
            return _record("I have conflicting naming details. Please review /structured.")
        return remember_origin_exchange("I don't know the story behind my name yet.")

    # ------------------------------------------------------------------
    # Development proposals
    # ------------------------------------------------------------------
    feedback = development_request(user_input)
    if feedback is not None:
        try:
            path = create_proposal(feedback, core.ollama_client,
                                   source=source_for_feedback(feedback))
            print(f"[Development proposal: {path}]")
            return _record("I saved a development proposal for your review.")
        except Exception as error:
            return _record(f"Could not draft a proposal: {type(error).__name__}: {error}")

    # ------------------------------------------------------------------
    # Autonomy mode command
    # ------------------------------------------------------------------
    autonomy_match = re.fullmatch(r"/autonomy(?:\s+(restricted|controlled|maximum))?",
                                  user_input.strip(), re.I)
    if autonomy_match:
        requested = autonomy_match.group(1)
        if requested is None:
            return _record(f"Autonomy mode: {core.policy.mode.value}.")
        mode = AutonomyMode(requested.casefold())
        if mode is core.policy.mode:
            return _record(f"Autonomy mode is already {mode.value}.")
        grant = core.policy.request_mode_change(mode)
        if grant is None:
            return _record("Policy change cancelled.")
        core.policy.set_mode(mode, authorization=grant)
        return _record(f"Autonomy mode changed to {mode.value}.")

    # ------------------------------------------------------------------
    # Deterministic intent routing (time, app-launch, exit)
    # No embedding or model call for these.
    # ------------------------------------------------------------------
    intent = core.recognize_intent(user_input)
    if intent and intent.get("intent") == "tool":
        tool_name = intent["tool_name"]
        arguments = intent["arguments"]
        route = intent.get("route", "")
        print(f"[Intent route: {route}, tool: {tool_name}]")

        # App-launch: request approval through the normal pipeline.
        if tool_name == "open_app":
            tool = core.registry.get(tool_name)
            if tool is None:
                return _record("Application launch tool is not registered.")
            decision = core.permission_manager.evaluate(
                tool.permission_level, tool.risk, operation=tool_name
            )
            grant = (None if decision.status == PermissionStatus.ALLOWED else
                     core.action_engine.request_approval(tool_name, arguments))
            if decision.status != PermissionStatus.ALLOWED and grant is None:
                app_name = arguments.get("name", "that application")
                return _record(
                    f"The action was not authorised, so I did not open {app_name}."
                )
            result = core.action_engine.execute(tool_name, arguments, approval_grant=grant)
            if result.success:
                app_name = (result.data or {}).get("opened") or arguments.get("name", "the application")
                reply = f"{app_name} is now open."
            else:
                app_name = arguments.get("name", "the application")
                reply = f"I couldn't open {app_name}. {result.message}"
            return _record(reply)

        # Other deterministic tools (get_time, etc.)
        result = core.execute_tool(tool_name, arguments)
        if not result.success:
            return _record(result.message)
        if tool_name == "get_time":
            data = result.data
            reply = (
                f"The current local time is {data['time']} "
                f"({data['timezone']}). Date: {data['date']}."
            )
            return _record(reply)
        return _record(result.message)

    # ------------------------------------------------------------------
    # Memory control (forget / mark finished) & Memory 2.0 lifecycle
    # ------------------------------------------------------------------
    lifecycle_reply = handle_memory_lifecycle(user_input, messages=messages)
    if lifecycle_reply is not None:
        if messages and messages[-1].get("pending_memory_action") == "correct" and messages[-1].get("content") == lifecycle_reply:
            return lifecycle_reply
        return _record(lifecycle_reply)

    if control_memories(user_input):
        # control_memories prints its own output; record a minimal entry.
        messages.extend([
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": "(memory control operation)"},
        ])
        return None

    # ------------------------------------------------------------------
    # Authoritative Unified Memory 2.0 context retrieval (SINGLE pass)
    # ------------------------------------------------------------------
    _unified_prefetched = None
    _prefetched_records = None
    _prefetched_semantic = None
    if (
        needs_personal_context(user_input)
        and get_context_memories is _DEFAULT_GET_CONTEXT_MEMORIES
    ):
        if get_unified_context_memories is not _DEFAULT_GET_UNIFIED_CONTEXT_MEMORIES:
            _u_lines, _u_res = get_unified_context_memories(user_input)
            _unified_prefetched = (_u_lines, _u_res)
            _prefetched_records = []
            _prefetched_semantic = []
        else:
            _u_lines, _u_res, _prefetched_records, _prefetched_semantic = _unified_memory_turn(user_input)
            _unified_prefetched = (_u_lines, _u_res)
        if _u_res.conflict_detected and _u_res.conflict_options:
            _clear_pending_memory_action(messages, action="resolve_conflict")
            opts = list(_u_res.conflict_options)
            desc = "; ".join(
                f"[{o['id']}] {o['attribute']}: {o['value']} ({o['source']}, {o['created_at']})"
                for o in opts
            )
            clarify = (
                f"I found conflicting saved facts: {desc}. "
                "Which memory ID should I keep? Reply 'keep <id>' or 'cancel'."
            )
            now_mono = time.monotonic()
            messages.append({"role": "user", "content": user_input})
            messages.append({
                "role": "assistant",
                "content": clarify,
                "pending_memory_action": "resolve_conflict",
                "pending_conflict": {
                    "attributes": list(_u_res.conflicting_attributes),
                    "options": opts,
                    "created_at": now_mono,
                    "expires_at": now_mono + CONFLICT_TTL_SECONDS,
                },
            })
            return clarify
        if _u_res.clarification_needed:
            names = ", ".join(_u_res.ambiguous_projects)
            clarify = f"I found multiple matching projects ({names}). Which one do you mean?"
            messages.append({"role": "user", "content": user_input})
            messages.append({
                "role": "assistant",
                "content": clarify,
                "pending_request": user_input,
            })
            return clarify

    # ------------------------------------------------------------------
    # Structured memory exact recall (reuses unified pass — no second DB read)
    # ------------------------------------------------------------------
    if answer_from_facts is not _DEFAULT_ANSWER_FROM_FACTS:
        reply = answer_from_facts(user_input)
    elif _prefetched_records is not None:
        reply = answer_from_facts(user_input, records=_prefetched_records)
    else:
        reply = answer_from_facts(user_input)
    if reply:
        return _record(reply)

    # ------------------------------------------------------------------
    # General conversation (no personal context needed)
    # ------------------------------------------------------------------
    if dialogue.is_conversation(user_input) and not is_personal_memory_question(user_input):
        return converse()

    # ------------------------------------------------------------------
    # Memory capture (approved facts)
    # ------------------------------------------------------------------
    if capture_memories(
        user_input,
        client=getattr(core, "ollama_client", None),
        allow_standalone_client=(core is None),
    ):
        # capture_memories printed its own confirmation; still record history.
        messages.extend([
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": "(memory saved)"},
        ])
        return None

    # ------------------------------------------------------------------
    # Personal memory lookup (reuses unified pass — no second DB/embedding read)
    # ------------------------------------------------------------------
    if is_personal_memory_question(user_input):
        try:
            if generate_local_memory_answer is not _DEFAULT_GENERATE_LOCAL_MEMORY_ANSWER:
                memory_result = generate_local_memory_answer(user_input)
            elif _prefetched_semantic is not None:
                memory_result = generate_local_memory_answer(
                    user_input,
                    semantic_memories=_prefetched_semantic,
                    allowed_records=_prefetched_records,
                )
            else:
                memory_result = generate_local_memory_answer(user_input)
        except Exception as error:
            print(f"[Memory lookup failed: {type(error).__name__}]")
            memory_result = {"status": "not_found"}

        if memory_result["status"] == "success":
            answer = memory_result["answer"]
            return _record(answer)

    # ------------------------------------------------------------------
    # Intelligence engine — LLM planning, action execution
    # ------------------------------------------------------------------
    if get_context_memories is not _DEFAULT_GET_CONTEXT_MEMORIES:
        context_lines = get_context_memories(user_input)
        unified_result = None
    elif _unified_prefetched is not None:
        context_lines, unified_result = _unified_prefetched
    else:
        context_lines, unified_result = get_unified_context_memories(user_input)
    if unified_result is not None and unified_result.clarification_needed:
        names = ", ".join(unified_result.ambiguous_projects)
        clarify = f"I found multiple matching projects ({names}). Which one do you mean?"
        messages.append({"role": "user", "content": user_input})
        messages.append({
            "role": "assistant",
            "content": clarify,
            "pending_request": user_input,
        })
        return clarify

    messages.append({"role": "user", "content": user_input})

    result = core.process_message(
        user_input, messages, context_lines,
        reply_language=reply_language,
        provenance=source,
    )

    if result.kind == "planning_error":
        record_event("planning_error")
        messages.pop()
        return "I had trouble understanding that. Please try again."

    # Offer grounded episode proposal for meaningful task outcomes (requires approval).
    # Only prompt when Schema v3 episodes storage is actually initialized.
    proposal = getattr(result, "episode_proposal", None)
    if proposal is not None and source in ("typed", "text", "voice"):
        try:
            v3_ready = has_v3_schema()
        except Exception:
            v3_ready = False
        if v3_ready:
            offer_task_episode_approval(proposal, source=source)

    reply = result.message

    # Anti-echo: if the engine returned the user's own words, replace it.
    _u = " ".join(user_input.casefold().split())
    _r = " ".join((reply or "").casefold().split())
    if _r == _u or (_u in _r and len(_r) < len(_u) + 20):
        reply = "I received your message but couldn't form a useful response. Please try again."

    entry = {"role": "assistant", "content": reply}
    if result.kind == "question":
        entry["pending_request"] = user_input
        entry["completed_steps"] = list(getattr(result, "execution_records", []))
    messages.append(entry)

    return reply

# =====================================
# MAIN APPLICATION
# =====================================

def main(*, voice_only=False):

    print("\nInitializing SHWAN...")

    # Initialize the memory system and SHWAN Core.
    try:

        initialize_memory()

    except Exception as error:

        print(
            f"Memory initialization failed: "
            f"{type(error).__name__}: {error}"
        )

        return

    try:
        from assistant.intelligence.task_store import TaskStore
        from memory.database import get_cipher
        cipher = get_cipher()
        task_store = TaskStore(
            encrypt=lambda s: cipher.encrypt(s.encode("utf-8")),
            decrypt=lambda b: cipher.decrypt(b).decode("utf-8"),
        )
        recovered = task_store.mark_interrupted_running_tasks()
        if recovered:
            print(f"[Recovered {recovered} interrupted task(s)]")
        core = SHWANCore(chat_model=CHAT_MODEL, task_store=task_store)

        print("SHWAN Core initialized.")

    except Exception as error:

        print(
            f"SHWAN Core initialization failed (encryption and task store are fail-closed): "
            f"{type(error).__name__}: {error}"
        )

        return

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    if voice_only:
        print("\nSHWAN is ready in hands-free voice mode.")
        voice_session.run(
            lambda text, language, source="voice": handle_message(
                core, messages, text, reply_language=language, source=source
            ),
            lambda text: (core.recognize_intent(text) or {}).get("intent") == "exit",
            hands_free=True,
        )
        return

    print("\nSHWAN is ready.")
    print("Type /help to see available commands.\n")

    while True:

        try:

            user_input = input("You: ").strip()
            if not user_input:
                continue

            # NATURAL-LANGUAGE EXIT
            intent = core.recognize_intent(user_input)

            if intent and intent.get("intent") == "exit":

                print("\nSHWAN: Alright. Shutting down. Goodbye.\n")
                break

            if user_input == "/exit":

                print("SHWAN: Goodbye.")
                break
                print("SHWAN: Goodbye.")
                break

            elif user_input in ("/voice", "/ptt"):

                voice_session.run(
                    lambda text, language, source="voice": handle_message(
                        core, messages, text, reply_language=language, source=source
                    ),
                    lambda text: (core.recognize_intent(text) or {}).get("intent") == "exit",
                    hands_free=user_input == "/voice",
                )
                print("Back to typing.")
                continue

            elif user_input == "/help":

                print_help()
                continue

            elif user_input == "/time":

                result = core.execute_tool(
                    "get_time",
                    {}
                )

                if result.success:

                    data = result.data

                    print(
                        f"\nSHWAN: The current local time is "
                        f"{data['time']} ({data['timezone']})."
                    )

                    print(
                        f"Date: {data['date']}\n"
                    )

                else:

                    print(
                        f"\nSHWAN: {result.message}\n"
                    )

                continue

            elif user_input == "/memory":

                display_memories()
                continue

            elif user_input == "/structured":

                display_structured_memory()
                continue

            elif user_input.startswith("/search "):

                query = user_input[
                    len("/search "):
                ].strip()

                if query:
                    search_memory_command(query)

                else:
                    print(
                        "SHWAN: Please enter a search query."
                    )

                continue

            elif user_input.startswith("/history "):

                try:

                    memory_id = int(
                        user_input[
                            len("/history "):
                        ].strip()
                    )

                    if memory_id <= 0:

                        print(
                            "SHWAN: Enter a positive memory ID."
                        )

                    else:

                        display_memory_history(memory_id)

                except ValueError:

                    print(
                        "SHWAN: Enter a valid memory ID."
                    )

                continue

            elif user_input.startswith("/delete "):

                try:

                    memory_id = int(
                        user_input[
                            len("/delete "):
                        ].strip()
                    )

                    if memory_id <= 0:

                        print(
                            "SHWAN: Enter a positive memory ID."
                        )

                    else:
                        grant = authorize_user_write(
                            "delete_memory", {"memory_id": memory_id},
                            f"Delete memory {memory_id}? Its history will be retained.",
                            resource_id=memory_id, strong=True,
                            source="typed_delete_request",
                        )
                        if grant is None:
                            print("SHWAN: Deletion cancelled.")
                        elif delete_memory(memory_id, authorization=grant):
                            print("SHWAN: Memory deleted.")
                        else:
                            print("SHWAN: Memory ID not found.")

                except ValueError:

                    print(
                        "SHWAN: Enter a valid memory ID."
                    )

                continue

            elif user_input.lower().startswith("remember:"):

                content = user_input[
                    len("remember:"):
                ].strip()

                if not content:

                    print(
                        "SHWAN: Please provide something to remember."
                    )

                    continue

                try:

                    embedding = generate_embedding(
                        content,
                        purpose="document"
                    )

                    duplicates = find_potential_duplicate_memories(
                        content,
                        embedding
                    )

                    action = handle_memory_update(
                        content,
                        embedding,
                        duplicates
                    )

                    if action == "save":

                        memory_type, subject, status = (
                            prepare_memory_metadata(content)
                        )

                        request = dict(category="general", content=content,
                                       embedding=embedding, memory_type=memory_type,
                                       subject=subject, status=status,
                                       attribute=None, value=None, source=None)
                        grant = authorize_user_write(
                            "save_memory", request,
                            "Save the memory shown above?",
                            source="explicit_remember_request",
                        )
                        if grant is None:
                            print("SHWAN: No memory was saved.")
                            continue
                        save_memory(
                            "general",
                            content,
                            embedding,
                            memory_type,
                            subject,
                            status,
                            authorization=grant,
                        )

                        print(
                            "\nSHWAN: New memory saved successfully."
                        )

                        print(
                            f"Type: {memory_type}"
                        )

                        print(
                            f"Subject: {subject}"
                        )

                        print(
                            f"Status: {status}"
                        )

                    elif action == "updated":

                        print(
                            "\nSHWAN: Memory update completed."
                        )

                    else:

                        print(
                            "\nSHWAN: No new memory was saved."
                        )

                except Exception as error:

                    print(
                        f"SHWAN: Could not process memory: "
                        f"{type(error).__name__}: {error}"
                    )

                continue
            intent = core.recognize_intent(user_input)

            if intent and intent.get("intent") == "exit":
                print("\nSHWAN: Alright. Shutting down. Goodbye.\n")
                break

            reply = handle_message(core, messages, user_input)

            if reply:
                print(f"\nSHWAN: {reply}\n")

        except KeyboardInterrupt:

            print(
                "\nSHWAN: Shutting down."
            )

            break

        except urllib.error.URLError as error:

            print(
                f"SHWAN: Cannot connect to Ollama: {error}"
            )

        except Exception as error:

            print(
                f"SHWAN: An error occurred: "
                f"{type(error).__name__}: {error}"
            )


# =====================================
# APPLICATION ENTRY POINT
# =====================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run SHWAN")
    parser.add_argument("--voice", action="store_true",
                        help="Start hands-free voice mode directly")
    options = parser.parse_args()
    main(voice_only=options.voice)
