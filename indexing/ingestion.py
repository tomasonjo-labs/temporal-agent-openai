import json
import pickle
from utils import safe_iso

from type import Transcript, TemporalEvent
from temporal_agent import TemporalAgent
from entity_resolution import EntityResolution
from invalidation_agent import InvalidationAgent, batch_process_invalidation


async def has_events(driver) -> bool:
    """Check if there are any events in the database."""
    records, _, _ = await driver.execute_query(
        "MATCH (e:Event) RETURN count(e) > 0 AS has_events"
    )
    return records[0]["has_events"] if records else False


async def insert_transcript(driver, transcript_data: dict) -> None:
    """Insert a transcript into Neo4j."""
    await driver.execute_query(
        """
        MERGE (t:Transcript {id: $id})
        SET t.text = $text,
            t.company = $company,
            t.date = $date,
            t.quarter = $quarter
        """,
        **transcript_data,
    )


async def insert_chunk(driver, chunk_data: dict) -> None:
    """Insert a chunk and connect it to its transcript."""
    await driver.execute_query(
        """
        MATCH (t:Transcript {id: $transcript_id})
        MERGE (c:Chunk {id: $id})
        SET c.text = $text,
            c.metadata = $metadata
        MERGE (c)-[:BELONGS_TO]->(t)
        """,
        **chunk_data,
    )


async def insert_event(driver, event_data: dict) -> None:
    """Insert an event and connect it to its chunk."""
    await driver.execute_query(
        """
        MATCH (c:Chunk {id: $chunk_id})
        MERGE (e:Event {id: $id})
        SET e.statement = $statement,
            e.embedding = $embedding,
            e.triplets = $triplets,
            e.statement_type = $statement_type,
            e.temporal_type = $temporal_type,
            e.created_at = $created_at,
            e.valid_at = $valid_at,
            e.expired_at = $expired_at,
            e.invalid_at = $invalid_at,
            e.invalidated_by = $invalidated_by
        MERGE (e)-[:BELONGS_TO]->(c)
        """,
        **event_data,
    )


async def insert_triplet(driver, triplet_data: dict) -> None:
    """Insert a triplet and connect it to its event."""
    await driver.execute_query(
        """
        MATCH (e:Event {id: $event_id})
        MATCH (subject:Entity {id: $subject_id})
        MATCH (object:Entity {id: $object_id})
        MERGE (t:Triplet {id: $id})
        SET t.event_id = $event_id,
            t.subject_name = $subject_name,
            t.subject_id = $subject_id,
            t.predicate = $predicate,
            t.object_name = $object_name,
            t.object_id = $object_id,
            t.value = $value
        MERGE (t)-[:BELONGS_TO]->(e)
        MERGE (subject)-[:SUBJECT]->(t)
        MERGE (object)-[:OBJECT]->(t)
        """,
        **triplet_data,
    )


async def insert_entity(driver, entity_data: dict) -> None:
    """Insert an entity into Neo4j."""
    await driver.execute_query(
        """
        MERGE (e:Entity {id: $id})
        SET e.name = $name,
            e.resolved_id = $resolved_id
        """,
        **entity_data,
    )


async def update_events_batch(driver, events: list) -> None:
    """Batch update events in Neo4j."""
    # Prepare batch data
    batch_data = []
    for event in events:
        batch_data.append(
            {
                "id": str(event.id),
                "invalid_at": safe_iso(event.invalid_at),
                "expired_at": safe_iso(event.expired_at),
                "invalidated_by": str(event.invalidated_by)
                if event.invalidated_by
                else None,
            }
        )

    # Use UNWIND for batch update
    await driver.execute_query(
        """
        UNWIND $batch AS event_data
        MATCH (e:Event {id: event_data.id})
        SET e.invalid_at = event_data.invalid_at,
            e.expired_at = event_data.expired_at,
            e.invalidated_by = event_data.invalidated_by
        """,
        batch=batch_data,
    )


async def ingest_transcript(
    transcript: Transcript,
    driver,
    temporal_agent: TemporalAgent,
    invalidation_agent: InvalidationAgent,
    entity_resolver: EntityResolution,
) -> None:
    """
    Ingest a Transcript object into the database, extracting and saving all chunks, events, triplets, and entities.
    """
    await insert_transcript(
        driver,
        {
            "id": str(transcript.id),
            "text": transcript.text,
            "company": transcript.company,
            "date": transcript.date,
            "quarter": transcript.quarter,
        },
    )

    (
        transcript,
        all_events,
        all_triplets,
        all_entities,
    ) = await temporal_agent.extract_transcript_events(transcript)
    await entity_resolver.resolve_entities_batch(all_entities)
    name_to_canonical = {
        entity.name: entity.resolved_id for entity in all_entities if entity.resolved_id
    }

    # Update triplets with resolved entity IDs
    for triplet in all_triplets:
        if triplet.subject_name in name_to_canonical:
            triplet.subject_id = name_to_canonical[triplet.subject_name]
        if triplet.object_name in name_to_canonical:
            triplet.object_id = name_to_canonical[triplet.object_name]

    # Invalidation processing with properly resolved triplet IDs
    events_to_update: list[TemporalEvent] = []
    if await has_events(driver):
        all_events, events_to_update = await batch_process_invalidation(
            driver, all_events, all_triplets, invalidation_agent
        )

    # Neo4j operations (transactions are handled automatically by execute_query)
    # Update existing events first (they're already in DB)
    if events_to_update:
        await update_events_batch(driver, events_to_update)
        print(f"Updated {len(events_to_update)} existing events")

    # Insert new data
    for chunk in transcript.chunks or []:
        chunk_dict = chunk.model_dump()
        await insert_chunk(
            driver,
            {
                "id": str(chunk_dict["id"]),
                "transcript_id": str(transcript.id),
                "text": chunk_dict["text"],
                "metadata": json.dumps(chunk_dict["metadata"]),
            },
        )

    for event in all_events:
        event_dict = {
            "id": str(event.id),
            "chunk_id": str(event.chunk_id),
            "statement": event.statement,
            "embedding": pickle.dumps(event.embedding)
            if event.embedding is not None
            else None,
            "triplets": event.triplets_json,
            "statement_type": event.statement_type.value
            if hasattr(event.statement_type, "value")
            else event.statement_type,
            "temporal_type": event.temporal_type.value
            if hasattr(event.temporal_type, "value")
            else event.temporal_type,
            "created_at": safe_iso(event.created_at),
            "valid_at": safe_iso(event.valid_at),
            "expired_at": safe_iso(event.expired_at),
            "invalid_at": safe_iso(event.invalid_at),
            "invalidated_by": str(event.invalidated_by)
            if event.invalidated_by
            else None,
        }

        await insert_event(driver, event_dict)

    for triplet in all_triplets:
        try:
            await insert_triplet(
                driver,
                {
                    "id": str(triplet.id),
                    "event_id": str(triplet.event_id),
                    "subject_name": triplet.subject_name,
                    "subject_id": str(triplet.subject_id),
                    "predicate": triplet.predicate,
                    "object_name": triplet.object_name,
                    "object_id": str(triplet.object_id),
                    "value": triplet.value,
                },
            )
        except KeyError as e:
            print(
                f"KeyError: {triplet.subject_name} or {triplet.object_name} not found in name_to_canonical"
            )
            print(f"Skipping triplet: Entity '{e.args[0]}' is unresolved.")
            continue

    # Deduplicate entities by id before insert
    unique_entities = {}
    for entity in all_entities:
        unique_entities[str(entity.id)] = entity

    for entity in unique_entities.values():
        await insert_entity(
            driver,
            {
                "id": str(entity.id),
                "name": entity.name,
                "resolved_id": str(entity.resolved_id),
            },
        )

    return None
