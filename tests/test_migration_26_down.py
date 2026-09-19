"""Migration 26 is only safe to ship if it can actually be rolled back.

26 redefines fn::vector_search for speed (migration 24's version computed the
cosine twice per row and resolved the parent source title during the scan).
The _down file restores migration 24's body verbatim. This pins that: roll the
pair forward, then back, and assert the function still answers — a down file
that restores a *broken* definition is worse than no down file, because it
turns a rollback into an outage.
"""

from pathlib import Path

import pytest
from surrealdb import AsyncSurreal

from open_notebook.database.async_migrate import AsyncMigrationManager

MIGRATIONS = Path("open_notebook/database/migrations")


def _rows(value: object) -> list[dict[str, object]]:
    assert isinstance(value, list)
    assert all(isinstance(row, dict) for row in value)
    return value


@pytest.mark.asyncio
async def test_down_migration_restores_a_working_vector_search() -> None:
    async with AsyncSurreal("mem://") as db:
        await db.use("migration26", "rollback")
        await db.query((MIGRATIONS / "1.surrealql").read_text())
        for migration in AsyncMigrationManager().up_migrations[23:]:
            await db.query(migration.sql)
        await db.query(
            """
            CREATE source:parent SET title = 'quasar source', full_text = 'quasar text';
            CREATE source_insight:insight SET source = source:parent,
                insight_type = 'summary', content = 'quasar evidence', embedding = [1.0, 0.0];
            """
        )
        # Forward: migration 26's rewrite.
        forward = _rows(
            await db.query(
                "RETURN fn::vector_search([1.0, 0.0], 10, true, false, 0.5, NONE);"
            )
        )
        assert str(forward[0]["id"]) == "source_insight:insight"
        assert str(forward[0]["parent_id"]) == "source:parent"

        # Back: migration 24's original body returns intact and still resolves.
        await db.query((MIGRATIONS / "26_down.surrealql").read_text())
        back = _rows(
            await db.query(
                "RETURN fn::vector_search([1.0, 0.0], 10, true, false, 0.5, NONE);"
            )
        )
        assert str(back[0]["id"]) == "source_insight:insight"
        assert str(back[0]["parent_id"]) == "source:parent"
        assert back[0]["similarity"] == forward[0]["similarity"]
