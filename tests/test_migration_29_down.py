"""Migration 29 (the fork's faster vector_search) can be rolled back, and keeps upstream's fix from 26.

29 redefines fn::vector_search for speed and carries upstream's "group, then order and limit" ending (#1431). Its down
file restores upstream's 26. A down file that restores a broken definition turns a rollback into an outage.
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
        await db.use("migration29", "rollback")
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
        # Forward: migration 29's rewrite.
        forward = _rows(
            await db.query(
                "RETURN fn::vector_search([1.0, 0.0], 10, true, false, 0.5, NONE);"
            )
        )
        assert str(forward[0]["id"]) == "source_insight:insight"
        assert str(forward[0]["parent_id"]) == "source:parent"

        # Back: upstream's migration 26 returns intact and still resolves.
        await db.query((MIGRATIONS / "29_down.surrealql").read_text())
        back = _rows(
            await db.query(
                "RETURN fn::vector_search([1.0, 0.0], 10, true, false, 0.5, NONE);"
            )
        )
        assert str(back[0]["id"]) == "source_insight:insight"
        assert str(back[0]["parent_id"]) == "source:parent"
        assert back[0]["similarity"] == forward[0]["similarity"]


@pytest.mark.asyncio
async def test_a_small_limit_keeps_the_best_match_not_the_first_id() -> None:
    """Upstream's #1431: `note:` sorts before `source:`, so a limit once returned notes only."""
    async with AsyncSurreal("mem://") as db:
        await db.use("migration29", "ordering")
        await db.query((MIGRATIONS / "1.surrealql").read_text())
        for migration in AsyncMigrationManager().up_migrations[23:]:
            await db.query(migration.sql)
        await db.query(
            """
            CREATE note:a SET title = 'weak', content = 'weak', embedding = [0.8, 0.6];
            CREATE note:b SET title = 'weak too', content = 'weak', embedding = [0.8, 0.6];
            CREATE source:best SET title = 'best', full_text = 'best';
            CREATE source_embedding:one SET source = source:best, order = 0, content = 'best', embedding = [1.0, 0.0];
            """
        )
        rows = _rows(await db.query("RETURN fn::vector_search([1.0, 0.0], 1, true, true, 0.5, NONE);"))
        assert [str(r["id"]) for r in rows] == ["source:best"]
