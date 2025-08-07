from rapidfuzz import fuzz
from typing import List
from typing import Any


from type import Entity

import string


async def get_all_canonical_entities(driver) -> List[Entity]:
    """
    Get all canonical entities from the entities table.
    Returns a list of dicts with id, name, type, and description.
    """
    records, _, _ = await driver.execute_query(
        """
        MATCH (e:Entity)
        RETURN e.id AS id, e.name AS name, e.type AS type, e.description AS description
        """
    )
    return [
        Entity(
            id=row["id"],
            name=row["name"],
            type=row["type"] or "",
            description=row["description"] or "",
        )
        for row in records
    ]


async def insert_canonical_entity(driver, entity: dict[str, Any]) -> None:
    """
    Insert a new canonical entity into the entities table.
    entity: dict with keys 'id', 'name', 'type', 'description'.
    """
    await driver.execute_query(
        """
        MERGE (e:Entity {id: $id})
        SET e.name = $name,
            e.type = $type,
            e.description = $description
        """,
        id=entity["id"],
        name=entity["name"],
        type=entity.get("type"),
        description=entity.get("description"),
    )


async def update_entity_references(driver, old_id: str, new_id: str) -> None:
    """
    Update all references from old_id to new_id in the database.
    """
    # Update resolved_id references in Entity nodes
    await driver.execute_query(
        """
        MATCH (e:Entity)
        WHERE e.resolved_id = $old_id
        SET e.resolved_id = $new_id
        """,
        old_id=old_id,
        new_id=new_id,
    )

    # Update subject relationships in Triplets
    await driver.execute_query(
        """
        MATCH (t:Triplet)
        WHERE t.subject_id = $old_id
        SET t.subject_id = $new_id
        """,
        old_id=old_id,
        new_id=new_id,
    )

    # Update object relationships in Triplets
    await driver.execute_query(
        """
        MATCH (t:Triplet)
        WHERE t.object_id = $old_id
        SET t.object_id = $new_id
        """,
        old_id=old_id,
        new_id=new_id,
    )


async def remove_entity(driver, entity_id: str) -> None:
    """
    Remove the entity from the entities table.
    """
    await driver.execute_query(
        """
        MATCH (e:Entity {id: $entity_id})
        DELETE e
        """,
        entity_id=entity_id,
    )


class EntityResolution:
    """
    Entity resolution class.
    """

    def __init__(self, driver):
        self.driver = driver
        self.global_canonicals: List[Entity] = []
        self.threshold = 80.0
        self.acronym_thresh = 98.0

    async def initialize(self):
        """
        Initialize the global canonicals list asynchronously.
        """
        self.global_canonicals = await get_all_canonical_entities(self.driver)

    async def resolve_entities_batch(
        self,
        batch_entities: List[Entity],
    ) -> None:
        """
        Orchestrate the scalable entity resolution workflow for a batch of entities.
        """
        type_groups = {
            t: [e for e in batch_entities if e.type == t]
            for t in set(e.type for e in batch_entities)
        }

        for entities in type_groups.values():
            clusters = self.group_entities_by_fuzzy_match(entities)

            for group in clusters.values():
                if not group:
                    continue
                local_canon = self.set_medoid_as_canonical_entity(group)
                if local_canon is None:
                    continue

                match = self.match_to_canonical_entity(
                    local_canon, self.global_canonicals
                )
                if " " in local_canon.name:  # Multi-word entity
                    acronym = "".join(word[0] for word in local_canon.name.split())
                    acronym_match = next(
                        (
                            c
                            for c in self.global_canonicals
                            if fuzz.ratio(acronym, c.name) >= self.acronym_thresh
                            and " " not in c.name
                        ),
                        None,
                    )
                    if acronym_match:
                        match = acronym_match

                if match:
                    canonical_id = match.id
                else:
                    await insert_canonical_entity(
                        self.driver,
                        {
                            "id": str(local_canon.id),
                            "name": local_canon.name,
                            "type": local_canon.type,
                            "description": local_canon.description,
                        },
                    )
                    canonical_id = local_canon.id
                    self.global_canonicals.append(local_canon)

                for entity in group:
                    entity.resolved_id = canonical_id
                    await self.driver.execute_query(
                        """
                        MATCH (e:Entity {id: $entity_id})
                        SET e.resolved_id = $resolved_id
                        """,
                        entity_id=str(entity.id),
                        resolved_id=str(canonical_id),
                    )

        # Clean up any acronym duplicates after processing all entities
        await self.merge_acronym_canonicals()

    def group_entities_by_fuzzy_match(
        self,
        entities: List[Entity],
    ) -> dict[str, List[Entity]]:
        """
        Group entities by fuzzy name similarity using rapidfuzz's partial_ratio.
        Returns a mapping from canonical name to list of grouped entities.
        """

        def clean(name: str) -> str:
            return (
                name.lower()
                .strip()
                .translate(str.maketrans("", "", string.punctuation))
            )

        name_to_entities: dict[str, List[Entity]] = {}
        cleaned_name_map: dict[str, str] = {}
        for entity in entities:
            name_to_entities.setdefault(entity.name, []).append(entity)
            cleaned_name_map[entity.name] = clean(entity.name)
        unique_names = list(name_to_entities.keys())

        clustered: dict[str, List[Entity]] = {}
        used = set()
        for name in unique_names:
            if name in used:
                continue
            clustered[name] = []
            for other_name in unique_names:
                if other_name in used:
                    continue
                score = fuzz.partial_ratio(
                    cleaned_name_map[name], cleaned_name_map[other_name]
                )
                if score >= self.threshold:
                    clustered[name].extend(name_to_entities[other_name])
                    used.add(other_name)
        return clustered

    def set_medoid_as_canonical_entity(self, entities: List[Entity]) -> Entity | None:
        """
        Select as canonical the entity in the group with the highest total similarity (sum of partial_ratio) to all others.
        Returns the medoid entity or None if the group is empty.
        """
        if not entities:
            return None

        def clean(name: str) -> str:
            return (
                name.lower()
                .strip()
                .translate(str.maketrans("", "", string.punctuation))
            )

        n = len(entities)
        scores = [0.0] * n
        for i in range(n):
            for j in range(n):
                if i != j:
                    s1 = clean(entities[i].name)
                    s2 = clean(entities[j].name)
                    scores[i] += fuzz.partial_ratio(s1, s2)
        max_idx = max(range(n), key=lambda idx: scores[idx])
        return entities[max_idx]

    def match_to_canonical_entity(
        self, entity: Entity, canonical_entities: List[Entity]
    ) -> Entity | None:
        """
        Fuzzy match a single entity to a list of canonical entities.
        Returns the best matching canonical entity or None if no match above self.threshold.
        """

        def clean(name: str) -> str:
            return (
                name.lower()
                .strip()
                .translate(str.maketrans("", "", string.punctuation))
            )

        best_score: float = 0
        best_canon = None
        for canon in canonical_entities:
            score = fuzz.partial_ratio(clean(entity.name), clean(canon.name))
            if score > best_score:
                best_score = score
                best_canon = canon
        if best_score >= self.threshold:
            return best_canon
        return None

    async def merge_acronym_canonicals(self) -> None:
        """
        Merge canonical entities where one is an acronym of another.
        """
        multi_word = [e for e in self.global_canonicals if " " in e.name]
        single_word = [e for e in self.global_canonicals if " " not in e.name]

        acronym_map = {}
        for entity in multi_word:
            acronym = "".join(word[0].upper() for word in entity.name.split())
            acronym_map[entity.id] = acronym

        for entity in multi_word:
            acronym = acronym_map[entity.id]
            for single_entity in single_word:
                score = fuzz.ratio(acronym, single_entity.name)
                if score >= self.threshold:
                    await update_entity_references(
                        self.driver, str(entity.id), str(single_entity.id)
                    )
                    await remove_entity(self.driver, str(entity.id))
                    self.global_canonicals.remove(entity)
                    break
