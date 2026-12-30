"""Strong project identity resolution to prevent cross-project leakage.

Generic words like ``ai``, ``app``, ``system``, ``assistant``, or ``project``
never uniquely identify a project. When multiple projects match a query,
resolution returns ``status="ambiguous"`` so callers ask for clarification
instead of leaking another project's memories.
"""

from dataclasses import dataclass
import re

from .normalization import STOPWORDS, normalize_text, tokens


GENERIC_PROJECT_TERMS = frozenset(
    "about active ai all any app application assistant bot build building "
    "code coding create creating current data dev developing development doing "
    "feature get got have help know list local mac macos make making my name "
    "new note notes on personal plan project projects remember show software "
    "status system task tasks tell thing tool update web work working".split()
)


@dataclass(frozen=True)
class ProjectResolution:
    """Result of resolving a natural-language query against known projects."""

    status: str  # "unique" | "ambiguous" | "overview" | "no_match" | "non_project"
    project_ids: tuple[str, ...] = ()
    candidate_names: tuple[str, ...] = ()
    matched_by: str = ""


def normalize_project_name(name: str) -> str:
    return normalize_text(name)


_OVERVIEW_VERBS = frozenset(
    "about active all any build building create creating current dev developing "
    "development doing get got have help know list make making my name new "
    "on personal plan project projects remember show status tell thing update "
    "work working".split()
)


def generic_qualifier_tokens(text: str) -> set[str]:
    """Generic noun qualifiers (ai, app, assistant, system, bot, tool, web, etc.)
    that can indicate ambiguity across projects but never uniquely identify one."""
    return (tokens(text) - STOPWORDS - _OVERVIEW_VERBS) & GENERIC_PROJECT_TERMS


def distinctive_tokens(text: str) -> set[str]:
    """Tokens specific enough to distinguish one project from another."""
    return tokens(text) - STOPWORDS - GENERIC_PROJECT_TERMS


def query_targets_project(question: str) -> bool:
    return bool(
        re.search(
            r"\b(?:project|projects|building|working on|developing|creating|milestone|decisions?)\b",
            (question or "").casefold(),
        )
    )


def _extract_aliases(project: dict) -> list[str]:
    meta = project.get("metadata")
    if isinstance(meta, dict):
        aliases = meta.get("aliases")
        if isinstance(aliases, (list, tuple)):
            return [str(a).strip() for a in aliases if isinstance(a, str) and a.strip()]
    return []


def _candidate_label(project: dict) -> str:
    return str(project.get("name") or project.get("value") or project.get("subject") or "").strip()


def _candidate_id(project: dict) -> str:
    if project.get("project_id") is not None:
        return str(project["project_id"])
    return str(project.get("id", ""))


def _phrase_in_query(phrase: str, q_norm: str) -> bool:
    norm = normalize_text(phrase)
    if not norm or norm in GENERIC_PROJECT_TERMS:
        return False
    return bool(re.search(rf"(?<![\w+#-]){re.escape(norm)}(?![\w+#-])", q_norm))


def resolve_project(
    question: str,
    projects: list[dict] | tuple[dict, ...],
    *,
    active_project_id: str | None = None,
) -> ProjectResolution:
    """Resolve ``question`` against project dicts deterministically.

    Each project dict may be a ``projects`` table record (with ``project_id``,
    ``name``, optional ``metadata``) or a legacy ``category='project'`` memory
    record (with ``id``, ``value``, ``subject``).
    """
    q_norm = normalize_text(question or "")
    if not q_norm:
        return ProjectResolution("non_project")

    if not projects:
        if query_targets_project(question):
            return ProjectResolution("no_match")
        return ProjectResolution("non_project")

    # 1. Explicit project_id mention takes absolute precedence.
    if active_project_id:
        for proj in projects:
            if _candidate_id(proj) == str(active_project_id):
                # Only use active_project_id if the query doesn't explicitly name another project.
                other_exact = [
                    p for p in projects
                    if _candidate_id(p) != str(active_project_id)
                    and _phrase_in_query(_candidate_label(p), q_norm)
                ]
                if not other_exact:
                    return ProjectResolution(
                        "unique",
                        project_ids=(str(active_project_id),),
                        candidate_names=(_candidate_label(proj),),
                        matched_by="active_project_id",
                    )

    # 2. Exact full name or explicit alias match.
    exact_matches = []
    for proj in projects:
        names = [_candidate_label(proj), *_extract_aliases(proj)]
        if any(_phrase_in_query(name, q_norm) for name in names if name):
            exact_matches.append(proj)
    if len(exact_matches) == 1:
        proj = exact_matches[0]
        return ProjectResolution(
            "unique",
            project_ids=(_candidate_id(proj),),
            candidate_names=(_candidate_label(proj),),
            matched_by="exact_name",
        )
    if len(exact_matches) > 1:
        return ProjectResolution(
            "ambiguous",
            project_ids=tuple(_candidate_id(p) for p in exact_matches),
            candidate_names=tuple(_candidate_label(p) for p in exact_matches),
            matched_by="exact_name_overlap",
        )

    # 3. Distinctive token overlap (excludes generic words like AI/app/assistant/system).
    q_distinct = distinctive_tokens(question)
    scored: list[tuple[int, dict]] = []
    if q_distinct:
        for proj in projects:
            label_text = " ".join((
                _candidate_label(proj),
                str(proj.get("subject") or ""),
                " ".join(_extract_aliases(proj)),
            ))
            p_distinct = distinctive_tokens(label_text)
            overlap = q_distinct & p_distinct
            if overlap:
                scored.append((len(overlap), proj))

    if scored:
        best_score = max(score for score, _ in scored)
        top = [proj for score, proj in scored if score == best_score]
        if len(top) == 1:
            proj = top[0]
            return ProjectResolution(
                "unique",
                project_ids=(_candidate_id(proj),),
                candidate_names=(_candidate_label(proj),),
                matched_by="distinctive_token",
            )
        return ProjectResolution(
            "ambiguous",
            project_ids=tuple(_candidate_id(p) for p in top),
            candidate_names=tuple(_candidate_label(p) for p in top),
            matched_by="distinctive_token_tie",
        )

    # 3b. Generic qualifier overlap (e.g. "AI assistant", "app", "system"):
    # Never uniquely select a project from generic words alone, but flag
    # ambiguity when multiple projects share those qualifiers so we ask for
    # clarification instead of guessing or leaking.
    q_generic = generic_qualifier_tokens(question)
    if q_generic:
        generic_matches = [
            proj for proj in projects
            if q_generic & tokens(" ".join((_candidate_label(proj), str(proj.get("subject") or ""))))
        ]
        if len(generic_matches) > 1:
            return ProjectResolution(
                "ambiguous",
                project_ids=tuple(_candidate_id(p) for p in generic_matches),
                candidate_names=tuple(_candidate_label(p) for p in generic_matches),
                matched_by="generic_term_overlap",
            )

    # 4. Generic project overview vs specific unmatched project vs non-project query.
    targets_proj = query_targets_project(question)
    if targets_proj and not q_distinct and not q_generic:
        return ProjectResolution(
            "overview",
            project_ids=tuple(_candidate_id(p) for p in projects),
            candidate_names=tuple(_candidate_label(p) for p in projects),
            matched_by="overview",
        )
    if targets_proj:
        return ProjectResolution("no_match", matched_by="unmatched_specific_project")
    return ProjectResolution("non_project")
