"""
Neo4j Client — manages the code, session, and provenance graph.
Provides methods to project events/artifacts into graph nodes
and query structural relationships.
"""

from __future__ import annotations

from typing import Any

from neo4j import GraphDatabase


class Neo4jClient:
    """
    Manages the Neo4j graph database connection.
    Executes Cypher queries for code AST and session provenance.
    """

    def __init__(self, uri: str = "bolt://localhost:7687", auth: tuple[str, str] = ("neo4j", "slm_password_2026")):
        self.driver = GraphDatabase.driver(uri, auth=auth)

    def close(self) -> None:
        """Close the driver connection."""
        self.driver.close()

    def query(self, cypher: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """
        Execute a read Cypher query.
        Returns a list of dictionaries representing the rows.
        """
        with self.driver.session() as session:
            result = session.run(cypher, parameters or {})
            return [dict(record) for record in result]

    def write(self, cypher: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """
        Execute a write Cypher query.
        Returns a list of dictionaries representing the rows.
        """
        with self.driver.session() as session:
            result = session.execute_write(lambda tx: tx.run(cypher, parameters or {}).data())
            return result

    def setup_constraints(self) -> None:
        """Ensure uniqueness constraints exist for core nodes."""
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (p:Project) REQUIRE p.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Session) REQUIRE s.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (t:Task) REQUIRE t.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (a:Artifact) REQUIRE a.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (f:File) REQUIRE f.path IS UNIQUE",
        ]
        for query in constraints:
            self.write(query)

    def ping(self) -> bool:
        """Check connection."""
        try:
            self.driver.verify_connectivity()
            return True
        except Exception:
            return False
