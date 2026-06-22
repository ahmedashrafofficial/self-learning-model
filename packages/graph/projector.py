"""
Projects extracted CodeGraphs and Session Events into Neo4j.
"""

from __future__ import annotations

from typing import Any

from packages.graph.neo4j_client import Neo4jClient
from packages.code_graph.extractor import CodeGraph


class GraphProjector:
    """Projects data into Neo4j."""
    
    def __init__(self, neo4j_client: Neo4jClient):
        self.client = neo4j_client

    def project_code_graph(self, graph: CodeGraph, project_id: str) -> None:
        """Upsert a CodeGraph into Neo4j."""
        
        # Upsert the File node
        self.client.write(
            """
            MERGE (f:File {path: $path})
            SET f.project_id = $project_id
            """,
            {"path": graph.file_path, "project_id": project_id}
        )
        
        # Upsert Nodes (Classes, Functions)
        for node in graph.nodes:
            self.client.write(
                """
                MERGE (n:CodeNode {name: $name, file_path: $path})
                SET n.type = $type,
                    n.start_line = $start_line,
                    n.end_line = $end_line
                MERGE (f:File {path: $path})
                MERGE (f)-[:DEFINES]->(n)
                """,
                {
                    "name": node.name,
                    "path": node.file_path,
                    "type": node.type,
                    "start_line": node.start_point[0],
                    "end_line": node.end_point[0],
                }
            )

        # Upsert Edges
        for edge in graph.edges:
            rel = edge.relationship.upper()
            # Dynamic relationship queries are tricky, use a safe static mapping or string concat
            # Only doing a simple CONTAINS, CALLS, IMPLEMENTS setup.
            cypher = f"""
            MATCH (source:CodeNode {{name: $source_name, file_path: $path}})
            MATCH (target:CodeNode {{name: $target_name}})
            MERGE (source)-[:{rel}]->(target)
            """
            self.client.write(cypher, {
                "source_name": edge.source_name,
                "target_name": edge.target_name,
                "path": graph.file_path
            })
            
        # Register imports
        for imp in graph.imports:
            self.client.write(
                """
                MERGE (f:File {path: $path})
                MERGE (i:ImportStatement {text: $imp})
                MERGE (f)-[:IMPORTS]->(i)
                """,
                {"path": graph.file_path, "imp": imp}
            )

    def project_event(self, event: Any) -> None:
        """
        Projects an Event from the event store into the Graph, building
        a provenance chain of trace -> session -> task -> model/tool.
        """
        # Ensure Session exists
        self.client.write(
            "MERGE (s:Session {id: $session_id})",
            {"session_id": event.session_id}
        )

        if event.type == "session.started":
            pass # Already merged
            
        elif event.type == "task.created":
            self.client.write(
                """
                MERGE (t:Task {id: $task_id})
                SET t.goal = $goal
                MERGE (s:Session {id: $session_id})
                MERGE (s)-[:HAS_TASK]->(t)
                """,
                {
                    "task_id": event.payload.get("task_id", event.trace_id),
                    "goal": event.payload.get("goal", ""),
                    "session_id": event.session_id
                }
            )
            
        elif event.type == "tool.requested":
            self.client.write(
                """
                MERGE (tc:ToolCall {id: $event_id})
                SET tc.tool_name = $tool_name,
                    tc.args = $args
                MERGE (s:Session {id: $session_id})
                MERGE (s)-[:USED_TOOL]->(tc)
                """,
                {
                    "event_id": event.event_id,
                    "tool_name": event.payload.get("tool", ""),
                    "args": str(event.payload.get("args", {})),
                    "session_id": event.session_id
                }
            )
            
        elif event.type == "artifact.created":
            self.client.write(
                """
                MERGE (a:Artifact {id: $artifact_id})
                SET a.path = $path,
                    a.sha256 = $sha256
                MERGE (s:Session {id: $session_id})
                MERGE (s)-[:PRODUCED]->(a)
                """,
                {
                    "artifact_id": event.payload.get("artifact_id", ""),
                    "path": event.payload.get("path", ""),
                    "sha256": event.payload.get("sha256", ""),
                    "session_id": event.session_id
                }
            )
