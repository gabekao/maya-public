from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from maya.graph import MemoryGraphService
from maya.mapping_runs import MemoryGraphMappingRunStore
from maya.memory import MemoryService
from maya.util import new_id, utc_now


class MemoryGraphMapper:
    """Propose governed graph structure from one accepted-memory corpus pass."""

    MAX_CANDIDATES = 40
    MAX_PROVIDER_PROPOSALS = 40
    MAX_ENTITY_CANDIDATES = 16
    MAX_ALIAS_CANDIDATES = 32
    MAX_ABOUT_CANDIDATES = 32
    MAX_AUTOMATED_EDGES_PER_MEMORY = 8
    MAX_AUTOMATED_ABOUT_PER_MEMORY = 2
    MAX_AUTOMATED_ABOUT_PER_ENTITY = 12
    # Relationship comparison grows much faster than the raw memory count.
    # Keep each automatic-reasoning call small enough to finish inside the
    # provider's practical request lifetime; fair coverage rotates subsequent
    # passes across the rest of the corpus.
    MAX_MEMORY_BATCH = 10
    FAIR_MEMORY_SLOTS = 4
    SEMANTIC_NEIGHBOR_SLOTS = 6
    ANCHOR_MEMORY_SLOTS = 6
    MAX_CORPUS_CHARACTERS = 32_000
    FAIR_CORPUS_CHARACTERS = 18_000
    MAX_GRAPH_CATALOG_CHARACTERS = 18_000
    MAX_PROMPT_INPUT_CHARACTERS = 80_000
    # Mapping can ask GLM to reason across a large, relational corpus. Keep a
    # long watchdog for genuinely stuck requests without truncating ordinary
    # automatic reasoning at the former three-minute boundary.
    PROVIDER_TIMEOUT_SECONDS = 900
    REQUIRED_MEMORY_SCOPES = frozenset({"retrieve", "external_prompt", "self_revision_evidence"})
    RELATION_ALLOWLIST = frozenset(
        {
            "supports",
            "contradicts",
            "refines",
            "elaborates",
            "same_episode",
        }
    )
    SYMMETRIC_RELATIONS = frozenset({"contradicts", "same_episode"})
    ALIAS_KIND_ALLOWLIST = frozenset(
        {
            "name",
            "nickname",
            "handle",
            "role",
            "abbreviation",
            "former_name",
            "description",
        }
    )

    def __init__(
        self,
        memories: MemoryService,
        graph: MemoryGraphService,
        brain: Any,
        embeddings: Any | None = None,
    ):
        self.memories = memories
        self.graph = graph
        self.brain = brain
        self.embeddings = embeddings
        self.runs = MemoryGraphMappingRunStore(memories.database)
        self._mapping_lock = asyncio.Lock()

    async def map_corpus(
        self,
        *,
        background_run_id: str | None = None,
    ) -> dict[str, Any]:
        """Run one visible pass while retaining the legacy Background receipt."""

        trigger = "background" if background_run_id else "manual"
        run, _ = self.runs.create(
            trigger=trigger,
            background_run_id=background_run_id,
            provider=self._provider_name(),
            model=self._model_name(),
            timeout_seconds=self._provider_timeout_seconds(),
        )
        result = await self.execute_run(str(run["id"]), propagate=True)
        return result or {}

    def queue_manual_run(self) -> dict[str, Any]:
        run, _ = self.runs.create(
            trigger="manual",
            background_run_id=None,
            provider=self._provider_name(),
            model=self._model_name(),
            timeout_seconds=self._provider_timeout_seconds(),
            reuse_active_manual=True,
        )
        return run

    async def execute_run(
        self,
        run_id: str,
        *,
        propagate: bool = False,
    ) -> dict[str, Any] | None:
        try:
            async with self._mapping_lock:
                current = self.runs.get(run_id)
                if current is None:
                    raise KeyError(run_id)
                if current["status"] == "completed":
                    result = current.get("result")
                    return result if isinstance(result, dict) else {}
                if current["status"] == "failed":
                    return None
                if current["status"] == "running":
                    return None
                claimed = self.runs.begin(
                    run_id,
                    detail=(
                        "Snapshotting eligible accepted memory versions and selecting "
                        f"a fair batch of at most {self.MAX_MEMORY_BATCH}."
                    ),
                )
                if not claimed:
                    return None
                result = await self._map_run(run_id)
                created = int(result.get("totalCreatedCandidateCount") or 0)
                skipped = len(result.get("skipped") or [])
                self.runs.complete(
                    run_id,
                    result=self.durable_result(result),
                    detail=(
                        f"Mapping completed with {created} governed candidate"
                        f"{'' if created == 1 else 's'} and {skipped} skipped proposal"
                        f"{'' if skipped == 1 else 's'}."
                    ),
                )
                return result
        except asyncio.CancelledError:
            self.runs.fail(
                run_id,
                error="Mapping task was cancelled during service shutdown.",
                error_code="service_shutdown",
                detail=(
                    "The mapping task stopped during service shutdown. "
                    "Already-written candidates remain unreviewed and auditable."
                ),
            )
            raise
        except TimeoutError:
            self.runs.fail(
                run_id,
                error=(
                    f"Provider did not finish within "
                    f"{self._provider_timeout_seconds()} seconds."
                ),
                error_code="provider_timeout",
                detail=(
                    "The structured mapping request timed out before one complete "
                    "JSON object was available. No partial or unvalidated provider "
                    "output was persisted."
                ),
            )
            if propagate:
                raise
            return None
        except Exception as error:
            error_code = str(getattr(error, "code", "mapping_failed"))
            error_message = str(error).strip() or error.__class__.__name__
            self.runs.fail(
                run_id,
                error=error_message,
                error_code=error_code,
                detail=(
                    (
                        "The provider finished without one valid JSON object. "
                        "No unvalidated provider output was persisted."
                    )
                    if error_code == "provider_invalid_json"
                    else (
                        "The mapping pass failed. Review the stored error; "
                        "already-written candidates, if any, remain unreviewed."
                    )
                ),
            )
            if propagate:
                raise
            return None

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self.runs.get(run_id)

    def list_runs(self, *, limit: int = 12) -> list[dict[str, Any]]:
        return self.runs.list(limit=limit)

    def reconcile_interrupted_runs(
        self,
        *,
        started_before: str,
    ) -> dict[str, Any]:
        return self.runs.reconcile_interrupted(started_before=started_before)

    async def _map_run(self, run_id: str) -> dict[str, Any]:
        """Make one model call and retain only bounded, unreviewed candidates."""

        run = self.runs.get(run_id)
        if run is None:
            raise KeyError(run_id)
        background_run_id = run.get("backgroundRunId")
        all_eligible_memories = self._eligible_memories()
        initial_memories, selection = self._select_memory_batch(
            all_eligible_memories
        )
        initial_by_id = {str(memory["id"]): memory for memory in initial_memories}
        initial_by_version = {
            str(memory["currentVersionId"]): memory for memory in initial_memories
        }
        if not initial_memories:
            reason = (
                "no_eligible_accepted_memories"
                if not all_eligible_memories
                else "no_memory_version_fits_character_budget"
            )
            detail = (
                "No accepted, consent-eligible memory versions are available to map."
                if not all_eligible_memories
                else (
                    "No whole eligible memory version fits the corpus character "
                    "budget. Nothing was truncated or disclosed."
                )
            )
            self.runs.transition(
                run_id,
                phase="validating",
                detail=detail,
                data={
                    "eligibleMemoryCount": len(all_eligible_memories),
                    "corpusCharacterLimit": self.MAX_CORPUS_CHARACTERS,
                    "oversizedMemoryCount": selection["oversizedMemoryCount"],
                },
                fields={
                    "eligible_memory_count": len(all_eligible_memories),
                    "selected_memory_count": 0,
                    "evidence_version_count": 0,
                },
            )
            return self._noop_result(
                reason=reason,
                eligible_count=len(all_eligible_memories),
                background_run_id=background_run_id,
                run_id=run_id,
            )
        corpus = [self._prompt_memory(memory) for memory in initial_memories]
        graph_catalog = self._existing_graph_catalog()
        disclosable_graph_catalog = self._disclosable_graph_catalog(
            graph_catalog
        )
        prompt_graph_catalog, catalog_characters = self._bounded_graph_catalog(
            disclosable_graph_catalog
        )
        messages = self._messages(corpus, prompt_graph_catalog)
        schema_hint = self._schema_hint()
        prompt_input_chars = self._prompt_characters(messages, schema_hint)
        while (
            prompt_input_chars > self.MAX_PROMPT_INPUT_CHARACTERS
            and prompt_graph_catalog["aliases"]
        ):
            prompt_graph_catalog["aliases"].pop()
            catalog_characters = self._catalog_characters(prompt_graph_catalog)
            messages = self._messages(corpus, prompt_graph_catalog)
            prompt_input_chars = self._prompt_characters(messages, schema_hint)
        while (
            prompt_input_chars > self.MAX_PROMPT_INPUT_CHARACTERS
            and prompt_graph_catalog["entities"]
        ):
            prompt_graph_catalog["entities"].pop()
            catalog_characters = self._catalog_characters(prompt_graph_catalog)
            messages = self._messages(corpus, prompt_graph_catalog)
            prompt_input_chars = self._prompt_characters(messages, schema_hint)
        while (
            prompt_input_chars > self.MAX_PROMPT_INPUT_CHARACTERS
            and len(initial_memories) > 1
        ):
            initial_memories.pop()
            corpus.pop()
            if selection["anchorMemoryCount"] > 0:
                selection["anchorMemoryCount"] -= 1
            elif selection["semanticNeighborCount"] > 0:
                selection["semanticNeighborCount"] -= 1
            else:
                selection["fairMemoryCount"] -= 1
            selection["corpusCharacters"] = self._corpus_characters(
                initial_memories
            )
            initial_by_id = {
                str(memory["id"]): memory for memory in initial_memories
            }
            initial_by_version = {
                str(memory["currentVersionId"]): memory
                for memory in initial_memories
            }
            messages = self._messages(corpus, prompt_graph_catalog)
            prompt_input_chars = self._prompt_characters(messages, schema_hint)
        if prompt_input_chars > self.MAX_PROMPT_INPUT_CHARACTERS:
            detail = (
                "No whole memory-version prompt fits the total input character "
                "budget after removing the optional graph catalog. Nothing was "
                "truncated or disclosed."
            )
            self.runs.transition(
                run_id,
                phase="validating",
                detail=detail,
                data={
                    "eligibleMemoryCount": len(all_eligible_memories),
                    "promptInputCharacters": prompt_input_chars,
                    "promptCharacterLimit": self.MAX_PROMPT_INPUT_CHARACTERS,
                },
                fields={
                    "eligible_memory_count": len(all_eligible_memories),
                    "selected_memory_count": 0,
                    "evidence_version_count": 0,
                    "prompt_input_chars": prompt_input_chars,
                    "existing_entity_count": len(graph_catalog["entities"]),
                    "existing_alias_count": len(graph_catalog["aliases"]),
                },
            )
            return self._noop_result(
                reason="no_memory_version_fits_prompt_character_budget",
                eligible_count=len(all_eligible_memories),
                background_run_id=background_run_id,
                run_id=run_id,
            )
        self.runs.record_evidence(run_id, initial_memories)
        self.runs.transition(
            run_id,
            phase="snapshotting",
            detail=(
                f"Selected {len(initial_memories)} of "
                f"{len(all_eligible_memories)} eligible memories using version-pinned "
                "round-robin coverage."
            ),
            data={
                "eligibleMemoryCount": len(all_eligible_memories),
                "selectedMemoryCount": len(initial_memories),
                "evidenceVersionCount": len(initial_by_version),
                "batchLimit": self.MAX_MEMORY_BATCH,
                "selectionStrategy": selection["strategy"],
                "fairMemoryCount": selection["fairMemoryCount"],
                "semanticNeighborCount": selection["semanticNeighborCount"],
                "anchorMemoryCount": selection["anchorMemoryCount"],
                "corpusCharacters": selection["corpusCharacters"],
                "corpusCharacterLimit": self.MAX_CORPUS_CHARACTERS,
                "promptCharacterLimit": self.MAX_PROMPT_INPUT_CHARACTERS,
                "catalogCharacters": catalog_characters,
                "catalogEntityCount": len(prompt_graph_catalog["entities"]),
                "catalogAliasCount": len(prompt_graph_catalog["aliases"]),
                "oversizedMemoryCount": selection["oversizedMemoryCount"],
            },
            fields={
                "eligible_memory_count": len(all_eligible_memories),
                "selected_memory_count": len(initial_memories),
                "evidence_version_count": len(initial_by_version),
                "prompt_input_chars": prompt_input_chars,
                "existing_entity_count": len(graph_catalog["entities"]),
                "existing_alias_count": len(graph_catalog["aliases"]),
            },
        )
        disclosure_id = self._record_disclosure(
            initial_memories,
            prompt_graph_catalog,
        )
        options: dict[str, Any] = {}
        if getattr(self.brain, "supports_usage_context", False):
            options["usage_context"] = {
                "mapping_run_id": run_id,
                "purpose": "memory_graph_mapping",
                "operation_id": disclosure_id,
            }
        if getattr(self.brain, "supports_json_generation_options", False):
            # Relationship quality benefits from reasoning across the supplied
            # evidence. Deliberately omit max_output_tokens so hidden reasoning
            # cannot exhaust a Maya-imposed ceiling before the JSON is emitted.
            options["reasoning"] = {"type": "enabled"}
            options["request_timeout_seconds"] = self._provider_timeout_seconds()
        if getattr(self.brain, "supports_json_streaming", False):
            options["stream_response"] = True
        provider_name = self._provider_name()
        streaming = bool(
            getattr(self.brain, "supports_json_streaming", False)
        )
        describe_execution = getattr(self.brain, "execution_metadata", None)
        execution_metadata = (
            dict(describe_execution("graph_mapping"))
            if callable(describe_execution)
            else {
                "provider": provider_name,
                "model": self._model_name(),
                "reasoningEffort": "auto",
                "outputTokenLimit": "provider_native",
            }
        )
        self.runs.transition(
            run_id,
            phase="awaiting_model",
            detail=(
                "Awaiting one structured JSON generation of entities, aliases, "
                "ABOUT attachments, and typed memory relationships. Transport "
                "chunks may keep the connection active, but no partial proposal "
                "is exposed or persisted. "
                f"The provider timeout is {self._provider_timeout_seconds()} seconds."
            ),
            data={
                **execution_metadata,
                "streaming": streaming,
                "partialOutputExposed": False,
            },
        )
        async with asyncio.timeout(self._provider_timeout_seconds()):
            response = await self.brain.complete_json(
                messages,
                schema_hint=schema_hint,
                **options,
            )
        response = response if isinstance(response, dict) else {}
        entity_proposals = response.get("entities")
        alias_proposals = response.get("aliases")
        about_proposals = response.get("aboutAttachments") or response.get(
            "about_attachments"
        )
        edge_proposals = response.get("edges")
        raw_entities = self._proposal_list(
            entity_proposals,
            self.MAX_ENTITY_CANDIDATES,
        )
        raw_aliases = self._proposal_list(
            alias_proposals,
            self.MAX_ALIAS_CANDIDATES,
        )
        raw_attachments = self._proposal_list(
            about_proposals,
            self.MAX_ABOUT_CANDIDATES,
        )
        raw_edges = self._proposal_list(
            edge_proposals,
            self.MAX_PROVIDER_PROPOSALS,
        )
        proposal_counts = {
            "entities": self._proposal_count(entity_proposals),
            "aliases": self._proposal_count(alias_proposals),
            "about": self._proposal_count(about_proposals),
            "edges": self._proposal_count(edge_proposals),
        }
        self.runs.transition(
            run_id,
            phase="validating",
            detail=(
                "Received structured JSON. Validating exact memory-version evidence, "
                "relation types, confidence, deduplication, and governance limits."
            ),
            data={"proposalCounts": proposal_counts},
            fields={
                "provider_proposal_count": sum(proposal_counts.values()),
                "proposal_counts_json": proposal_counts,
            },
        )

        current_memories = self._eligible_memories()
        current_by_id = {str(memory["id"]): memory for memory in current_memories}
        current_by_version = {
            str(memory["currentVersionId"]): memory for memory in current_memories
        }
        existing_entities = {str(entity["id"]): entity for entity in graph_catalog["entities"]}
        entity_refs: dict[str, dict[str, Any]] = dict(existing_entities)
        occupied_entity_labels = {
            self._normalize_text(entity.get("label")) for entity in existing_entities.values()
        }
        created_entities: list[dict[str, Any]] = []
        created_aliases: list[dict[str, Any]] = []
        created_about: list[dict[str, Any]] = []
        created_edges: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = [
            {
                "kind": kind,
                "index": limit,
                "reason": "provider_category_limit",
                "detail": f"{count - limit} excess proposals were not processed.",
            }
            for kind, count, limit in (
                ("entity", proposal_counts["entities"], self.MAX_ENTITY_CANDIDATES),
                ("alias", proposal_counts["aliases"], self.MAX_ALIAS_CANDIDATES),
                ("about", proposal_counts["about"], self.MAX_ABOUT_CANDIDATES),
                ("edge", proposal_counts["edges"], self.MAX_PROVIDER_PROPOSALS),
            )
            if count > limit
        ]

        self.runs.transition(
            run_id,
            phase="persisting_entities",
            detail=(
                f"Validating and persisting up to {self.MAX_ENTITY_CANDIDATES} "
                "unreviewed entity candidates."
            ),
            data={"proposalCount": proposal_counts["entities"]},
        )
        for index, proposal in enumerate(raw_entities):
            if len(created_entities) >= self.MAX_ENTITY_CANDIDATES:
                break
            validated, reason = self._validate_entity_proposal(
                proposal,
                initial_by_version=initial_by_version,
                current_by_version=current_by_version,
            )
            if validated is None:
                skipped.append({"kind": "entity", "index": index, "reason": reason})
                continue
            temp_id = validated["tempId"]
            normalized_label = self._normalize_text(validated["label"])
            if temp_id in entity_refs:
                skipped.append(
                    {
                        "kind": "entity",
                        "index": index,
                        "reason": "duplicate_entity_ref",
                    }
                )
                continue
            if normalized_label in occupied_entity_labels:
                skipped.append(
                    {
                        "kind": "entity",
                        "index": index,
                        "reason": "entity_label_already_exists",
                    }
                )
                continue
            try:
                candidate = self.graph.create_entity_candidate(
                    label=validated["label"],
                    description=validated["description"],
                    confidence=validated["confidence"],
                    source_refs=[
                        f"memory-version:{version_id}"
                        for version_id in validated["evidenceMemoryVersionIds"]
                    ],
                    actor="maya_graph_mapper",
                    node_kind="entity",
                )
            except (KeyError, ValueError) as error:
                skipped.append(
                    {
                        "kind": "entity",
                        "index": index,
                        "reason": "entity_candidate_rejected",
                        "detail": str(error)[:500],
                    }
                )
                continue
            self._require_unreviewed_candidate(candidate, "entity")
            created_entities.append(candidate)
            entity_refs[temp_id] = candidate
            occupied_entity_labels.add(normalized_label)

        self.runs.transition(
            run_id,
            phase="persisting_aliases",
            detail=(
                f"Entity pass created {len(created_entities)} candidate"
                f"{'' if len(created_entities) == 1 else 's'}. "
                f"Now validating up to {self.MAX_ALIAS_CANDIDATES} aliases."
            ),
            data={
                "createdEntityCandidateCount": len(created_entities),
                "skippedCount": len(skipped),
            },
            fields={
                "created_candidate_count": len(created_entities),
                "skipped_count": len(skipped),
                "created_counts_json": {
                    "entities": len(created_entities),
                    "aliases": 0,
                    "about": 0,
                    "edges": 0,
                },
            },
        )
        existing_alias_keys = {
            (
                str(alias.get("entityNodeId") or ""),
                self._normalize_text(alias.get("normalizedAlias") or alias.get("alias")),
            )
            for alias in graph_catalog["aliases"]
        }
        for index, proposal in enumerate(raw_aliases):
            if len(created_aliases) >= self.MAX_ALIAS_CANDIDATES:
                break
            validated, reason = self._validate_alias_proposal(
                proposal,
                entity_refs=entity_refs,
                initial_by_version=initial_by_version,
                current_by_version=current_by_version,
            )
            if validated is None:
                skipped.append({"kind": "alias", "index": index, "reason": reason})
                continue
            entity = entity_refs[validated["entityRef"]]
            alias_key = (
                str(entity["id"]),
                self._normalize_text(validated["alias"]),
            )
            if alias_key in existing_alias_keys:
                skipped.append(
                    {
                        "kind": "alias",
                        "index": index,
                        "reason": "alias_already_exists",
                    }
                )
                continue
            try:
                candidate = self.graph.create_alias_candidate(
                    entity_node_id=str(entity["id"]),
                    alias=validated["alias"],
                    alias_kind=validated["aliasKind"],
                    confidence=validated["confidence"],
                    source_refs=[
                        f"memory-version:{version_id}"
                        for version_id in validated["evidenceMemoryVersionIds"]
                    ],
                    actor="maya_graph_mapper",
                )
            except (KeyError, ValueError) as error:
                skipped.append(
                    {
                        "kind": "alias",
                        "index": index,
                        "reason": "alias_candidate_rejected",
                        "detail": str(error)[:500],
                    }
                )
                continue
            self._require_unreviewed_candidate(candidate, "alias")
            created_aliases.append(candidate)
            existing_alias_keys.add(alias_key)

        self.runs.transition(
            run_id,
            phase="persisting_about",
            detail=(
                f"Alias pass created {len(created_aliases)} candidate"
                f"{'' if len(created_aliases) == 1 else 's'}. "
                "Now validating bounded memory-to-entity ABOUT attachments."
            ),
            data={
                "createdAliasCandidateCount": len(created_aliases),
                "skippedCount": len(skipped),
            },
            fields={
                "created_candidate_count": len(created_entities)
                + len(created_aliases),
                "skipped_count": len(skipped),
                "created_counts_json": {
                    "entities": len(created_entities),
                    "aliases": len(created_aliases),
                    "about": 0,
                    "edges": 0,
                },
            },
        )
        edge_degrees, about_memory_degrees, about_entity_degrees = self._existing_degrees()
        seen_about: set[tuple[str, str]] = set()
        for index, proposal in enumerate(raw_attachments):
            if len(created_about) >= self.MAX_ABOUT_CANDIDATES:
                break
            validated, reason = self._validate_about_proposal(
                proposal,
                entity_refs=entity_refs,
                initial_by_id=initial_by_id,
                current_by_id=current_by_id,
            )
            if validated is None:
                skipped.append({"kind": "about", "index": index, "reason": reason})
                continue
            entity = entity_refs[validated["targetEntityRef"]]
            source_node_id = f"memory:{validated['sourceMemoryId']}"
            target_node_id = str(entity["id"])
            dedupe_key = (source_node_id, target_node_id)
            if dedupe_key in seen_about:
                skipped.append(
                    {
                        "kind": "about",
                        "index": index,
                        "reason": "duplicate_proposal",
                    }
                )
                continue
            seen_about.add(dedupe_key)
            if (
                about_memory_degrees.get(source_node_id, 0) >= self.MAX_AUTOMATED_ABOUT_PER_MEMORY
                or about_entity_degrees.get(target_node_id, 0)
                >= self.MAX_AUTOMATED_ABOUT_PER_ENTITY
            ):
                skipped.append(
                    {
                        "kind": "about",
                        "index": index,
                        "reason": "automated_about_fanout_limit",
                    }
                )
                continue
            try:
                candidate = self.graph.create_edge_candidate(
                    source_node_id=source_node_id,
                    target_node_id=target_node_id,
                    relation_type="about",
                    rationale=validated["rationale"],
                    confidence=validated["confidence"],
                    source_refs=["memory-version:" + validated["sourceMemoryVersionId"]],
                    actor="maya_graph_mapper",
                )
            except (KeyError, ValueError) as error:
                skipped.append(
                    {
                        "kind": "about",
                        "index": index,
                        "reason": "about_candidate_rejected",
                        "detail": str(error)[:500],
                    }
                )
                continue
            self._require_unreviewed_candidate(candidate, "about")
            created_about.append(candidate)
            about_memory_degrees[source_node_id] = about_memory_degrees.get(source_node_id, 0) + 1
            about_entity_degrees[target_node_id] = about_entity_degrees.get(target_node_id, 0) + 1

        self.runs.transition(
            run_id,
            phase="persisting_edges",
            detail=(
                f"ABOUT pass created {len(created_about)} candidate"
                f"{'' if len(created_about) == 1 else 's'}. "
                "Now validating governed typed memory relationships."
            ),
            data={
                "createdAboutCandidateCount": len(created_about),
                "skippedCount": len(skipped),
            },
            fields={
                "created_candidate_count": len(created_entities)
                + len(created_aliases)
                + len(created_about),
                "skipped_count": len(skipped),
                "created_counts_json": {
                    "entities": len(created_entities),
                    "aliases": len(created_aliases),
                    "about": len(created_about),
                    "edges": 0,
                },
            },
        )
        seen_edges: set[tuple[str, str, str]] = set()
        for index, proposal in enumerate(raw_edges):
            if len(created_edges) >= self.MAX_CANDIDATES:
                break
            validated, reason = self._validate_proposal(
                proposal,
                initial_by_id=initial_by_id,
                current_by_id=current_by_id,
            )
            if validated is None:
                skipped.append({"kind": "edge", "index": index, "reason": reason})
                continue

            source_id = validated["sourceMemoryId"]
            target_id = validated["targetMemoryId"]
            relation_type = validated["relationType"]
            dedupe_key = self._dedupe_key(source_id, target_id, relation_type)
            if dedupe_key in seen_edges:
                skipped.append(
                    {
                        "kind": "edge",
                        "index": index,
                        "reason": "duplicate_proposal",
                    }
                )
                continue
            seen_edges.add(dedupe_key)

            source_node_id = f"memory:{source_id}"
            target_node_id = f"memory:{target_id}"
            if (
                edge_degrees.get(source_node_id, 0) >= self.MAX_AUTOMATED_EDGES_PER_MEMORY
                or edge_degrees.get(target_node_id, 0) >= self.MAX_AUTOMATED_EDGES_PER_MEMORY
            ):
                skipped.append(
                    {
                        "kind": "edge",
                        "index": index,
                        "reason": "automated_fanout_limit",
                    }
                )
                continue

            try:
                candidate = self.graph.create_edge_candidate(
                    source_node_id=source_node_id,
                    target_node_id=target_node_id,
                    relation_type=relation_type,
                    rationale=validated["rationale"],
                    confidence=validated["confidence"],
                    source_refs=[
                        "memory-version:" + validated["sourceMemoryVersionId"],
                        "memory-version:" + validated["targetMemoryVersionId"],
                    ],
                    actor="maya_graph_mapper",
                )
            except (KeyError, ValueError) as error:
                skipped.append(
                    {
                        "kind": "edge",
                        "index": index,
                        "reason": "graph_candidate_rejected",
                        "detail": str(error)[:500],
                    }
                )
                continue

            self._require_unreviewed_candidate(candidate, "edge")
            created_edges.append(candidate)
            edge_degrees[source_node_id] = edge_degrees.get(source_node_id, 0) + 1
            edge_degrees[target_node_id] = edge_degrees.get(target_node_id, 0) + 1

        total_created = (
            len(created_entities) + len(created_aliases) + len(created_about) + len(created_edges)
        )
        created_counts = {
            "entities": len(created_entities),
            "aliases": len(created_aliases),
            "about": len(created_about),
            "edges": len(created_edges),
        }
        self.runs.transition(
            run_id,
            phase="validating",
            detail=(
                "Persistence pass finished. Finalizing the governed receipt and "
                "leaving all created graph records unreviewed."
            ),
            data={
                "createdCandidateCounts": created_counts,
                "skippedCount": len(skipped),
                "autoAcceptedCount": 0,
            },
            fields={
                "created_candidate_count": total_created,
                "skipped_count": len(skipped),
                "created_counts_json": created_counts,
            },
        )
        return {
            "outcome": "mapped" if total_created else "noop",
            "eligibleMemoryCount": len(all_eligible_memories),
            "selectedMemoryCount": len(initial_memories),
            # Retain the original edge-oriented fields for callers and receipts.
            "providerProposalCount": proposal_counts["edges"],
            "createdCandidateCount": len(created_edges),
            "createdCandidates": created_edges,
            "createdEntityCandidateCount": len(created_entities),
            "createdEntityCandidates": created_entities,
            "createdAliasCandidateCount": len(created_aliases),
            "createdAliasCandidates": created_aliases,
            "createdAboutCandidateCount": len(created_about),
            "createdAboutCandidates": created_about,
            "totalProviderProposalCount": sum(proposal_counts.values()),
            "totalCreatedCandidateCount": total_created,
            "skipped": skipped,
            "autoAcceptedCount": 0,
            "disclosureId": disclosure_id,
            "backgroundRunId": background_run_id,
            "mappingRunId": run_id,
        }

    def _eligible_memories(self) -> list[dict[str, Any]]:
        eligible = []
        for memory in self.memories.list("active"):
            scopes = set(memory.get("consentScopes") or [])
            if memory.get("reviewState") != "accepted":
                continue
            if not self.REQUIRED_MEMORY_SCOPES.issubset(scopes):
                continue
            if not memory.get("currentVersionId"):
                continue
            eligible.append(memory)
        eligible.sort(key=lambda memory: str(memory["id"]))
        return eligible

    def _select_memory_batch(
        self,
        eligible: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        within_character_budget = [
            memory
            for memory in eligible
            if self._corpus_characters([memory]) <= self.MAX_CORPUS_CHARACTERS
        ]
        oversized_memory_count = len(eligible) - len(within_character_budget)
        if (
            len(within_character_budget) <= self.MAX_MEMORY_BATCH
            and self._corpus_characters(within_character_budget)
            <= self.MAX_CORPUS_CHARACTERS
        ):
            selected = self._fit_whole_memories(
                within_character_budget,
                existing=[],
                character_limit=self.MAX_CORPUS_CHARACTERS,
                item_limit=self.MAX_MEMORY_BATCH,
            )
            return selected, {
                "strategy": (
                    "all_eligible_within_batch_limit"
                    if len(selected) == len(eligible)
                    else "whole_version_corpus_character_budget"
                ),
                "fairMemoryCount": len(selected),
                "semanticNeighborCount": 0,
                "anchorMemoryCount": 0,
                "corpusCharacters": self._corpus_characters(selected),
                "oversizedMemoryCount": oversized_memory_count,
            }
        version_ids = [
            str(memory["currentVersionId"])
            for memory in within_character_budget
            if memory.get("currentVersionId")
        ]
        coverage = self.runs.coverage(version_ids)
        importance_rank = {"high": 0, "normal": 1, "low": 2}

        def fairness_key(memory: dict[str, Any]) -> tuple[Any, ...]:
            version_id = str(memory["currentVersionId"])
            selected_count, last_selected_at = coverage.get(version_id, (0, ""))
            return (
                selected_count,
                last_selected_at,
                importance_rank.get(str(memory.get("importance") or "normal"), 1),
                str(memory.get("updatedAt") or ""),
                str(memory["id"]),
            )

        fair_candidates = sorted(within_character_budget, key=fairness_key)[
            : self.FAIR_MEMORY_SLOTS
        ]
        fair = self._fit_whole_memories(
            fair_candidates,
            existing=[],
            character_limit=self.FAIR_CORPUS_CHARACTERS,
            item_limit=self.FAIR_MEMORY_SLOTS,
        )
        if not fair:
            fair = self._fit_whole_memories(
                fair_candidates,
                existing=[],
                character_limit=self.MAX_CORPUS_CHARACTERS,
                item_limit=1,
            )
        selected_ids = {str(memory["id"]) for memory in fair}
        by_id = {
            str(memory["id"]): memory
            for memory in within_character_budget
        }
        semantic_candidates: list[dict[str, Any]] = []
        semantic_seen = set(selected_ids)
        if self.embeddings is not None:
            ranked_by_seed: list[list[dict[str, Any]]] = []
            for seed in fair:
                ranked = self.embeddings.rank(
                    str(seed.get("content") or ""),
                    within_character_budget,
                    limit=self.SEMANTIC_NEIGHBOR_SLOTS + 2,
                )
                ranked_by_seed.append(
                    [
                        by_id[str(match["memoryId"])]
                        for match in ranked
                        if str(match.get("memoryId") or "") in by_id
                        and str(match.get("memoryId") or "") not in selected_ids
                    ]
                )
            depth = 0
            while len(semantic_candidates) < self.SEMANTIC_NEIGHBOR_SLOTS:
                added = False
                for ranked in ranked_by_seed:
                    if depth >= len(ranked):
                        continue
                    candidate = ranked[depth]
                    candidate_id = str(candidate["id"])
                    if candidate_id in semantic_seen:
                        continue
                    semantic_candidates.append(candidate)
                    semantic_seen.add(candidate_id)
                    added = True
                    if len(semantic_candidates) >= self.SEMANTIC_NEIGHBOR_SLOTS:
                        break
                if not added and all(depth >= len(ranked) - 1 for ranked in ranked_by_seed):
                    break
                depth += 1
        semantic_neighbors = self._fit_whole_memories(
            semantic_candidates,
            existing=fair,
            character_limit=self.MAX_CORPUS_CHARACTERS,
            item_limit=self.SEMANTIC_NEIGHBOR_SLOTS,
        )
        selected_ids.update(str(memory["id"]) for memory in semantic_neighbors)
        graph_degrees = self._memory_graph_degrees()

        def anchor_key(memory: dict[str, Any]) -> tuple[Any, ...]:
            memory_id = str(memory["id"])
            version_id = str(memory["currentVersionId"])
            selected_count, last_selected_at = coverage.get(version_id, (0, ""))
            degree = graph_degrees.get(memory_id, 0)
            return (
                0 if degree > 0 else 1,
                -degree,
                importance_rank.get(str(memory.get("importance") or "normal"), 1),
                0 if selected_count > 0 else 1,
                -selected_count,
                last_selected_at,
                memory_id,
            )

        anchors = sorted(
            (
                memory
                for memory in within_character_budget
                if str(memory["id"]) not in selected_ids
            ),
            key=anchor_key,
        )
        anchors = self._fit_whole_memories(
            anchors,
            existing=[*fair, *semantic_neighbors],
            character_limit=self.MAX_CORPUS_CHARACTERS,
            item_limit=max(
                0,
                self.MAX_MEMORY_BATCH - len(fair) - len(semantic_neighbors),
            ),
        )
        selected = [*fair, *semantic_neighbors, *anchors]
        return selected, {
            "strategy": (
                f"{self.FAIR_MEMORY_SLOTS}_least_covered_seeds_plus_"
                f"{self.SEMANTIC_NEIGHBOR_SLOTS}_embedding_neighbors_with_"
                "stable_graph_anchor_fallback_and_"
                "whole_version_character_budget"
            ),
            "fairMemoryCount": len(fair),
            "semanticNeighborCount": len(semantic_neighbors),
            "anchorMemoryCount": len(anchors),
            "corpusCharacters": self._corpus_characters(selected),
            "oversizedMemoryCount": oversized_memory_count,
        }

    def _fit_whole_memories(
        self,
        candidates: list[dict[str, Any]],
        *,
        existing: list[dict[str, Any]],
        character_limit: int,
        item_limit: int,
    ) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        for memory in candidates:
            if len(selected) >= item_limit:
                break
            proposed = [*existing, *selected, memory]
            if self._corpus_characters(proposed) <= character_limit:
                selected.append(memory)
        return selected

    def _corpus_characters(self, memories: list[dict[str, Any]]) -> int:
        return len(
            json.dumps(
                [self._prompt_memory(memory) for memory in memories],
                ensure_ascii=False,
                sort_keys=True,
            )
        )

    def _memory_graph_degrees(self) -> dict[str, int]:
        snapshot = self.graph.snapshot(
            include_inactive=True,
            include_isolated=True,
            limit=self.graph.MAX_LIMIT,
        )
        memory_by_node = {
            str(node["id"]): str(node["memoryId"])
            for node in snapshot.get("nodes", [])
            if node.get("memoryId")
        }
        degrees = {memory_id: 0 for memory_id in memory_by_node.values()}
        for edge in snapshot.get("edges", []):
            if edge.get("reviewState") in {"disputed", "rejected"}:
                continue
            if edge.get("lifecycle") not in {"active", "candidate", "staged"}:
                continue
            for endpoint in ("sourceId", "targetId"):
                memory_id = memory_by_node.get(str(edge.get(endpoint) or ""))
                if memory_id is not None:
                    degrees[memory_id] = degrees.get(memory_id, 0) + 1
        return degrees

    def _provider_name(self) -> str:
        explicit = str(getattr(self.brain, "provider", "") or "").strip()
        if explicit:
            return explicit
        class_name = self.brain.__class__.__name__
        if class_name == "GLMBrainProvider":
            return "z.ai"
        if class_name == "DeepSeekBackgroundReviewProvider":
            return "deepseek"
        if class_name == "MockBrainProvider":
            return "mock"
        return class_name

    def _provider_timeout_seconds(self) -> int:
        configured = getattr(self.brain, "timeout_seconds", None)
        if configured is None:
            return self.PROVIDER_TIMEOUT_SECONDS
        try:
            return max(
                1,
                min(
                    self.PROVIDER_TIMEOUT_SECONDS,
                    int(float(configured)),
                ),
            )
        except (TypeError, ValueError):
            return self.PROVIDER_TIMEOUT_SECONDS

    def _model_name(self) -> str:
        return str(
            getattr(self.brain, "model", None)
            or getattr(self.brain, "model_name", None)
            or self.brain.__class__.__name__
        )

    @staticmethod
    def _noop_result(
        *,
        reason: str,
        eligible_count: int,
        background_run_id: str | None,
        run_id: str,
    ) -> dict[str, Any]:
        return {
            "outcome": "noop",
            "reason": reason,
            "eligibleMemoryCount": eligible_count,
            "selectedMemoryCount": 0,
            "providerProposalCount": 0,
            "createdCandidateCount": 0,
            "createdCandidates": [],
            "createdEntityCandidateCount": 0,
            "createdEntityCandidates": [],
            "createdAliasCandidateCount": 0,
            "createdAliasCandidates": [],
            "createdAboutCandidateCount": 0,
            "createdAboutCandidates": [],
            "totalProviderProposalCount": 0,
            "totalCreatedCandidateCount": 0,
            "skipped": [],
            "autoAcceptedCount": 0,
            "disclosureId": None,
            "backgroundRunId": background_run_id,
            "mappingRunId": run_id,
        }

    @staticmethod
    def durable_result(result: dict[str, Any]) -> dict[str, Any]:
        """Keep progress durable without retaining a second copy of memory content."""

        return {
            key: result.get(key)
            for key in (
                "outcome",
                "reason",
                "eligibleMemoryCount",
                "selectedMemoryCount",
                "providerProposalCount",
                "createdCandidateCount",
                "createdEntityCandidateCount",
                "createdAliasCandidateCount",
                "createdAboutCandidateCount",
                "totalProviderProposalCount",
                "totalCreatedCandidateCount",
                "autoAcceptedCount",
                "disclosureId",
                "backgroundRunId",
                "mappingRunId",
            )
            if key in result
        } | {
            "createdCandidateIds": [
                str(candidate["id"])
                for category in (
                    "createdEntityCandidates",
                    "createdAliasCandidates",
                    "createdAboutCandidates",
                    "createdCandidates",
                )
                for candidate in result.get(category) or []
                if isinstance(candidate, dict) and candidate.get("id")
            ],
            "skipped": [
                {
                    key: item.get(key)
                    for key in ("kind", "index", "reason")
                    if key in item
                }
                for item in result.get("skipped") or []
                if isinstance(item, dict)
            ],
        }

    @staticmethod
    def _prompt_memory(memory: dict[str, Any]) -> dict[str, Any]:
        return {
            "memoryId": memory["id"],
            "memoryVersionId": memory["currentVersionId"],
            "kind": memory["kind"],
            "subject": memory["subject"],
            "content": memory["content"],
            "importance": memory["importance"],
            "confidence": memory["confidence"],
            "confidenceBasis": memory["confidenceBasis"],
            "sourceRefs": memory.get("sourceRefs") or [],
            "updatedAt": memory.get("updatedAt"),
        }

    def _existing_graph_catalog(self) -> dict[str, list[dict[str, Any]]]:
        snapshot = self.graph.snapshot(
            include_inactive=True,
            include_isolated=True,
            limit=self.graph.MAX_LIMIT,
        )
        entities = [
            {
                "id": node["id"],
                "nodeKind": node["type"],
                "label": node["label"],
                "description": node.get("description"),
                "lifecycle": node.get("lifecycle"),
                    "reviewState": node.get("reviewState"),
                    "currentVersionId": node.get("currentVersionId"),
                    "consentScopes": node.get("consentScopes") or [],
                }
            for node in snapshot.get("nodes", [])
            if node.get("type") == "entity"
            and node.get("lifecycle") not in {"purged", "soft_deleted", "superseded"}
        ]
        aliases: list[dict[str, Any]] = []
        list_aliases = getattr(self.graph, "list_aliases", None)
        if callable(list_aliases):
            aliases = list_aliases(include_inactive=True, limit=self.graph.MAX_LIMIT)
        elif isinstance(snapshot.get("aliases"), list):
            aliases = list(snapshot["aliases"])
        return {
            "entities": entities,
            "aliases": [
                {
                    "id": alias.get("id"),
                    "entityNodeId": alias.get("entityNodeId"),
                    "alias": alias.get("alias"),
                    "normalizedAlias": alias.get("normalizedAlias"),
                    "aliasKind": alias.get("aliasKind"),
                    "lifecycle": alias.get("lifecycle"),
                    "reviewState": alias.get("reviewState"),
                    "consentScopes": alias.get("consentScopes") or [],
                }
                for alias in aliases
                if alias.get("lifecycle") not in {"purged", "soft_deleted", "superseded"}
            ],
        }

    @staticmethod
    def _disclosable_graph_catalog(
        catalog: dict[str, list[dict[str, Any]]],
    ) -> dict[str, list[dict[str, Any]]]:
        entities = [
            entity
            for entity in catalog["entities"]
            if entity.get("reviewState") not in {"disputed", "rejected"}
            and "external_prompt" in set(entity.get("consentScopes") or [])
        ]
        entity_ids = {str(entity["id"]) for entity in entities}
        aliases = [
            alias
            for alias in catalog["aliases"]
            if str(alias.get("entityNodeId") or "") in entity_ids
            and alias.get("reviewState") not in {"disputed", "rejected"}
            and "external_prompt" in set(alias.get("consentScopes") or [])
        ]
        return {"entities": entities, "aliases": aliases}

    def _bounded_graph_catalog(
        self,
        catalog: dict[str, list[dict[str, Any]]],
    ) -> tuple[dict[str, list[dict[str, Any]]], int]:
        bounded: dict[str, list[dict[str, Any]]] = {
            "entities": [],
            "aliases": [],
        }
        entities = sorted(
            catalog["entities"],
            key=lambda entity: (
                0 if entity.get("reviewState") == "accepted" else 1,
                0 if entity.get("lifecycle") == "active" else 1,
                str(entity.get("label") or "").casefold(),
                str(entity.get("id") or ""),
            ),
        )
        for entity in entities:
            proposed = {
                "entities": [*bounded["entities"], entity],
                "aliases": bounded["aliases"],
            }
            if self._catalog_characters(proposed) <= self.MAX_GRAPH_CATALOG_CHARACTERS:
                bounded["entities"].append(entity)
        included_entity_ids = {
            str(entity["id"]) for entity in bounded["entities"]
        }
        aliases = sorted(
            (
                alias
                for alias in catalog["aliases"]
                if str(alias.get("entityNodeId") or "") in included_entity_ids
            ),
            key=lambda alias: (
                0 if alias.get("reviewState") == "accepted" else 1,
                0 if alias.get("lifecycle") == "active" else 1,
                str(alias.get("normalizedAlias") or alias.get("alias") or ""),
                str(alias.get("id") or ""),
            ),
        )
        for alias in aliases:
            proposed = {
                "entities": bounded["entities"],
                "aliases": [*bounded["aliases"], alias],
            }
            if self._catalog_characters(proposed) <= self.MAX_GRAPH_CATALOG_CHARACTERS:
                bounded["aliases"].append(alias)
        return bounded, self._catalog_characters(bounded)

    @staticmethod
    def _catalog_characters(
        catalog: dict[str, list[dict[str, Any]]],
    ) -> int:
        return len(
            json.dumps(
                catalog,
                ensure_ascii=False,
                sort_keys=True,
            )
        )

    @staticmethod
    def _prompt_characters(
        messages: list[dict[str, str]],
        schema_hint: dict[str, Any],
    ) -> int:
        return sum(
            len(str(message.get("content") or "")) for message in messages
        ) + len(json.dumps(schema_hint, ensure_ascii=False, sort_keys=True))

    @classmethod
    def _messages(
        cls,
        corpus: list[dict[str, Any]],
        graph_catalog: dict[str, list[dict[str, Any]]],
    ) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "MEMORY_GRAPH_CORPUS_MAPPING\n"
                    "Perform one bounded semantic mapping pass over the supplied "
                    "accepted memory versions. Propose only entities, aliases, ABOUT "
                    "attachments, and memory relationships whose specific meaning is "
                    "supported by the content. Use only exact IDs and versions supplied. "
                    "Every proposal must cite the exact supporting memoryVersionId values. "
                    "Reuse an existing entity ID when it denotes the same real subject; "
                    "do not create near-duplicate entity nodes. Keep ambiguous names "
                    "ambiguous rather than merging entities. Maya or the user may be "
                    "concrete entities when the evidence supports that identity, but "
                    "their centrality is never by itself a reason to attach a memory. "
                    "Generic words such as person, memory, feeling, and project are not "
                    "entities on their own. An alias is a genuine alternate reference to "
                    "one entity, not merely a related word or shared theme. Keep every "
                    "rationale and description concise. Return no more than "
                    f"{cls.MAX_ENTITY_CANDIDATES} entities, "
                    f"{cls.MAX_ALIAS_CANDIDATES} aliases, "
                    f"{cls.MAX_ABOUT_CANDIDATES} ABOUT attachments, and "
                    f"{cls.MAX_CANDIDATES} typed memory edges; do not pad any category "
                    "to its limit.\n\n"
                    "ABOUT attachments organize a memory under a concrete entity. Propose "
                    f"no more than {cls.MAX_AUTOMATED_ABOUT_PER_MEMORY} per memory, and "
                    "avoid hub entities that broadly attach the corpus. ABOUT is not a "
                    "semantic memory-to-memory relation and must appear only in "
                    "aboutAttachments.\n\n"
                    "Allowed memory-to-memory relations:\n"
                    "- supports: the source supplies concrete evidence for the target.\n"
                    "- contradicts: the two memories make materially incompatible claims.\n"
                    "- refines: the source narrows or corrects the target.\n"
                    "- elaborates: the source adds specific explanatory detail to the target.\n"
                    "- same_episode: both memories describe the same bounded event.\n\n"
                    "Do not propose ABOUT links in edges. Do not connect memories merely "
                    "because they share words, subject labels, broad themes, emotional "
                    "tone, or both concern the user, Maya, their relationship, or the same "
                    "project. Do not create a broad user-node or Maya-node fanout. Every "
                    "proposed edge must add concrete retrieval value beyond lexical "
                    "similarity. Prefer no candidate over a weak association. These are "
                    "unreviewed proposals only; do not claim any is accepted, active, "
                    "canonical, or proof of entity identity."
                ),
            },
            {
                "role": "user",
                "content": "ACCEPTED_MEMORY_CORPUS_JSON\n"
                + json.dumps(corpus, ensure_ascii=False, sort_keys=True),
            },
            {
                "role": "user",
                "content": "EXISTING_ENTITY_ALIAS_CATALOG_JSON\n"
                + json.dumps(
                    graph_catalog,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            },
        ]

    @classmethod
    def _schema_hint(cls) -> dict[str, Any]:
        return {
            "entities": [
                {
                    "tempId": "unique temporary reference, such as entity-1",
                    "nodeKind": "entity",
                    "label": "specific canonical display label",
                    "description": "bounded evidence-supported description",
                    "confidence": 0.0,
                    "evidenceMemoryVersionIds": [
                        "one or more exact supplied memoryVersionId values"
                    ],
                }
            ],
            "aliases": [
                {
                    "entityRef": "existing entity ID or entity tempId above",
                    "alias": "genuine alternate reference",
                    "aliasKind": "|".join(sorted(cls.ALIAS_KIND_ALLOWLIST)),
                    "confidence": 0.0,
                    "evidenceMemoryVersionIds": [
                        "one or more exact supplied memoryVersionId values"
                    ],
                }
            ],
            "aboutAttachments": [
                {
                    "sourceMemoryId": "exact supplied memoryId",
                    "sourceMemoryVersionId": "its exact supplied memoryVersionId",
                    "targetEntityRef": "existing entity ID or entity tempId above",
                    "rationale": "specific reason this memory concerns that entity",
                    "confidence": 0.0,
                }
            ],
            "edges": [
                {
                    "sourceMemoryId": "exact supplied memoryId",
                    "sourceMemoryVersionId": "its exact supplied memoryVersionId",
                    "targetMemoryId": "different exact supplied memoryId",
                    "targetMemoryVersionId": "its exact supplied memoryVersionId",
                    "relationType": "|".join(sorted(cls.RELATION_ALLOWLIST)),
                    "rationale": "specific semantic basis, not lexical similarity",
                    "confidence": 0.0,
                }
            ],
        }

    @classmethod
    def _validate_entity_proposal(
        cls,
        proposal: Any,
        *,
        initial_by_version: dict[str, dict[str, Any]],
        current_by_version: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, str]:
        if not isinstance(proposal, dict):
            return None, "proposal_not_object"
        temp_id = str(proposal.get("tempId") or proposal.get("temp_id") or "").strip()
        node_kind = (
            str(proposal.get("nodeKind") or proposal.get("node_kind") or "entity").strip().lower()
        )
        label = re.sub(r"\s+", " ", str(proposal.get("label") or "")).strip()
        description = str(proposal.get("description") or "").strip()
        confidence = cls._confidence(proposal.get("confidence"))
        versions, version_reason = cls._evidence_versions(
            proposal,
            initial_by_version=initial_by_version,
            current_by_version=current_by_version,
        )
        if not temp_id or len(temp_id) > 120:
            return None, "invalid_temp_id"
        if node_kind != "entity":
            return None, "node_kind_not_allowed"
        if not 2 <= len(label) <= 300:
            return None, "invalid_entity_label"
        if not 3 <= len(description) <= 4_000:
            return None, "invalid_entity_description"
        if confidence is None:
            return None, "invalid_confidence"
        if versions is None:
            return None, version_reason
        return (
            {
                "tempId": temp_id,
                "label": label,
                "description": description,
                "confidence": confidence,
                "evidenceMemoryVersionIds": versions,
            },
            "",
        )

    @classmethod
    def _validate_alias_proposal(
        cls,
        proposal: Any,
        *,
        entity_refs: dict[str, dict[str, Any]],
        initial_by_version: dict[str, dict[str, Any]],
        current_by_version: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, str]:
        if not isinstance(proposal, dict):
            return None, "proposal_not_object"
        entity_ref = str(
            proposal.get("entityRef")
            or proposal.get("entity_ref")
            or proposal.get("entityNodeId")
            or ""
        ).strip()
        alias = re.sub(r"\s+", " ", str(proposal.get("alias") or "")).strip()
        alias_kind = (
            str(proposal.get("aliasKind") or proposal.get("alias_kind") or "name").strip().lower()
        )
        confidence = cls._confidence(proposal.get("confidence"))
        versions, version_reason = cls._evidence_versions(
            proposal,
            initial_by_version=initial_by_version,
            current_by_version=current_by_version,
        )
        if entity_ref not in entity_refs:
            return None, "unknown_entity_ref"
        if not 1 <= len(alias) <= 300:
            return None, "invalid_alias"
        if alias_kind not in cls.ALIAS_KIND_ALLOWLIST:
            return None, "alias_kind_not_allowed"
        if confidence is None:
            return None, "invalid_confidence"
        if versions is None:
            return None, version_reason
        return (
            {
                "entityRef": entity_ref,
                "alias": alias,
                "aliasKind": alias_kind,
                "confidence": confidence,
                "evidenceMemoryVersionIds": versions,
            },
            "",
        )

    @classmethod
    def _validate_about_proposal(
        cls,
        proposal: Any,
        *,
        entity_refs: dict[str, dict[str, Any]],
        initial_by_id: dict[str, dict[str, Any]],
        current_by_id: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, str]:
        if not isinstance(proposal, dict):
            return None, "proposal_not_object"
        source_id = str(proposal.get("sourceMemoryId") or "").strip()
        source_version_id = str(proposal.get("sourceMemoryVersionId") or "").strip()
        target_ref = str(
            proposal.get("targetEntityRef")
            or proposal.get("target_entity_ref")
            or proposal.get("entityRef")
            or ""
        ).strip()
        rationale = str(proposal.get("rationale") or "").strip()
        confidence = cls._confidence(proposal.get("confidence"))
        if source_id not in initial_by_id:
            return None, "endpoint_not_in_eligible_corpus"
        if source_version_id != str(initial_by_id[source_id]["currentVersionId"]):
            return None, "provider_version_mismatch"
        if source_id not in current_by_id or source_version_id != str(
            current_by_id[source_id]["currentVersionId"]
        ):
            return None, "endpoint_version_became_stale"
        if target_ref not in entity_refs:
            return None, "unknown_entity_ref"
        if len(rationale) < 10:
            return None, "rationale_too_short"
        if confidence is None:
            return None, "invalid_confidence"
        return (
            {
                "sourceMemoryId": source_id,
                "sourceMemoryVersionId": source_version_id,
                "targetEntityRef": target_ref,
                "rationale": rationale,
                "confidence": confidence,
            },
            "",
        )

    @classmethod
    def _validate_proposal(
        cls,
        proposal: Any,
        *,
        initial_by_id: dict[str, dict[str, Any]],
        current_by_id: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, str]:
        if not isinstance(proposal, dict):
            return None, "proposal_not_object"
        source_id = str(proposal.get("sourceMemoryId") or "").strip()
        target_id = str(proposal.get("targetMemoryId") or "").strip()
        source_version_id = str(proposal.get("sourceMemoryVersionId") or "").strip()
        target_version_id = str(proposal.get("targetMemoryVersionId") or "").strip()
        relation_type = str(proposal.get("relationType") or "").strip().lower()
        rationale = str(proposal.get("rationale") or "").strip()
        confidence = cls._confidence(proposal.get("confidence"))

        if not source_id or not target_id or source_id == target_id:
            return None, "invalid_endpoints"
        if relation_type not in cls.RELATION_ALLOWLIST:
            return None, "relation_not_allowed"
        if confidence is None:
            return None, "invalid_confidence"
        if len(rationale) < 10:
            return None, "rationale_too_short"

        initial_source = initial_by_id.get(source_id)
        initial_target = initial_by_id.get(target_id)
        if initial_source is None or initial_target is None:
            return None, "endpoint_not_in_eligible_corpus"
        if source_version_id != str(initial_source["currentVersionId"]) or target_version_id != str(
            initial_target["currentVersionId"]
        ):
            return None, "provider_version_mismatch"

        current_source = current_by_id.get(source_id)
        current_target = current_by_id.get(target_id)
        if current_source is None or current_target is None:
            return None, "endpoint_no_longer_eligible"
        if source_version_id != str(current_source["currentVersionId"]) or target_version_id != str(
            current_target["currentVersionId"]
        ):
            return None, "endpoint_version_became_stale"

        return (
            {
                "sourceMemoryId": source_id,
                "sourceMemoryVersionId": source_version_id,
                "targetMemoryId": target_id,
                "targetMemoryVersionId": target_version_id,
                "relationType": relation_type,
                "rationale": rationale,
                "confidence": confidence,
            },
            "",
        )

    @classmethod
    def _evidence_versions(
        cls,
        proposal: dict[str, Any],
        *,
        initial_by_version: dict[str, dict[str, Any]],
        current_by_version: dict[str, dict[str, Any]],
    ) -> tuple[list[str] | None, str]:
        raw = (
            proposal.get("evidenceMemoryVersionIds")
            or proposal.get("evidence_memory_version_ids")
            or []
        )
        if not isinstance(raw, list):
            return None, "evidence_versions_not_list"
        versions = list(
            dict.fromkeys(str(version).strip() for version in raw if str(version).strip())
        )
        if not versions or len(versions) > 8:
            return None, "invalid_evidence_version_count"
        if not set(versions).issubset(initial_by_version):
            return None, "evidence_version_not_in_eligible_corpus"
        if not set(versions).issubset(current_by_version):
            return None, "evidence_version_became_stale"
        return versions, ""

    @staticmethod
    def _confidence(value: Any) -> float | None:
        try:
            confidence = float(value)
        except (TypeError, ValueError):
            return None
        return confidence if 0 <= confidence <= 1 else None

    @staticmethod
    def _proposal_list(value: Any, limit: int) -> list[Any]:
        return list(value[:limit]) if isinstance(value, list) else []

    @staticmethod
    def _proposal_count(value: Any) -> int:
        return len(value) if isinstance(value, list) else 0

    @staticmethod
    def _normalize_text(value: Any) -> str:
        return re.sub(r"\s+", " ", str(value or "").strip()).casefold()

    @staticmethod
    def _require_unreviewed_candidate(
        candidate: dict[str, Any],
        kind: str,
    ) -> None:
        if (
            candidate.get("lifecycle") != "candidate"
            or candidate.get("reviewState") != "unreviewed"
        ):
            raise RuntimeError(
                f"Automated graph mapping may only create unreviewed {kind} candidates."
            )

    @classmethod
    def _dedupe_key(
        cls,
        source_id: str,
        target_id: str,
        relation_type: str,
    ) -> tuple[str, str, str]:
        if relation_type in cls.SYMMETRIC_RELATIONS:
            source_id, target_id = sorted((source_id, target_id))
        return relation_type, source_id, target_id

    def _existing_degrees(
        self,
    ) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
        snapshot = self.graph.snapshot(
            include_inactive=True,
            include_isolated=True,
            limit=self.graph.MAX_LIMIT,
        )
        edge_degrees = {
            str(node["id"]): int(node.get("degree") or 0) for node in snapshot.get("nodes", [])
        }
        about_memory: dict[str, int] = {}
        about_entity: dict[str, int] = {}
        for edge in snapshot.get("edges", []):
            if edge.get("relationType") != "about":
                continue
            source_id = str(edge["sourceId"])
            target_id = str(edge["targetId"])
            about_memory[source_id] = about_memory.get(source_id, 0) + 1
            about_entity[target_id] = about_entity.get(target_id, 0) + 1
        return edge_degrees, about_memory, about_entity

    def _record_disclosure(
        self,
        memories: list[dict[str, Any]],
        graph_catalog: dict[str, list[dict[str, Any]]],
    ) -> str:
        disclosure_id = new_id("disclosure")
        memory_ids = [str(memory["id"]) for memory in memories]
        source_refs = sorted(
            {
                str(source_ref)
                for memory in memories
                for source_ref in memory.get("sourceRefs") or []
            }
            | {
                f"memory-graph-node:{entity['id']}"
                for entity in graph_catalog["entities"]
            }
            | {
                f"memory-graph-alias:{alias['id']}"
                for alias in graph_catalog["aliases"]
            }
        )
        provider = str(getattr(self.brain, "model", None) or self.brain.__class__.__name__)
        with self.memories.database.transaction() as connection:
            connection.execute(
                """
                INSERT INTO external_disclosures(
                    id, session_id, provider, purpose, identity_hash,
                    memory_ids_json, source_ids_json, created_at
                ) VALUES (?, NULL, ?, 'memory_graph_mapping', NULL, ?, ?, ?)
                """,
                (
                    disclosure_id,
                    provider,
                    json.dumps(memory_ids, ensure_ascii=False, sort_keys=True),
                    json.dumps(source_refs, ensure_ascii=False, sort_keys=True),
                    utc_now(),
                ),
            )
        return disclosure_id
