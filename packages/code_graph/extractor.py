"""
Extracts structural elements (Classes, Functions, Imports) from code files
using Tree-sitter, mapping them to a unified CodeGraph format.
"""

from __future__ import annotations

import tree_sitter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class CodeNode(BaseModel):
    """A node in the code graph (Class, Function, Interface)."""
    type: str  # class, function, interface, method
    name: str
    file_path: str
    start_point: tuple[int, int]
    end_point: tuple[int, int]


class CodeEdge(BaseModel):
    """An edge between code nodes."""
    source_name: str
    target_name: str
    relationship: str  # IMPLEMENTS, CALLS, CONTAINS


class CodeGraph(BaseModel):
    """A collection of nodes and edges extracted from a file."""
    file_path: str
    nodes: list[CodeNode] = Field(default_factory=list)
    edges: list[CodeEdge] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)


class ASTExtractor:
    """
    Parses code files using Tree-sitter and extracts a canonical CodeGraph.
    Currently supports Python. Easily extensible to TS/JS, Dart, C#.
    """

    def __init__(self):
        try:
            import tree_sitter_python
            
            # For tree-sitter 0.21.x:
            if hasattr(tree_sitter, "Language"):
                self.py_lang = tree_sitter.Language(tree_sitter_python.language(), "python")
                self.py_parser = tree_sitter.Parser()
                self.py_parser.set_language(self.py_lang)
            else:
                self.py_lang = None
                self.py_parser = None
        except ImportError:
            self.py_lang = None
            self.py_parser = None

    def extract(self, file_path: str | Path, source_code: bytes, language: str = "python") -> CodeGraph:
        """Extract a structured CodeGraph from source code bytes."""
        if language != "python" or not self.py_parser:
            return CodeGraph(file_path=str(file_path))

        tree = self.py_parser.parse(source_code)
        
        graph = CodeGraph(file_path=str(file_path))
        self._traverse_python(tree.root_node, graph)
        return graph

    def _traverse_python(self, node: Any, graph: CodeGraph, parent_name: str | None = None) -> None:
        """Recursively traverse Python AST."""
        if node.type == "class_definition":
            name_node = node.child_by_field_name("name")
            if name_node:
                class_name = name_node.text.decode("utf8")
                graph.nodes.append(CodeNode(
                    type="class",
                    name=class_name,
                    file_path=graph.file_path,
                    start_point=node.start_point,
                    end_point=node.end_point,
                ))
                if parent_name:
                    graph.edges.append(CodeEdge(
                        source_name=parent_name,
                        target_name=class_name,
                        relationship="CONTAINS"
                    ))
                
                # Check for base classes (implements/extends)
                args = node.child_by_field_name("superclasses")
                if args:
                    for child in args.children:
                        if child.type == "identifier":
                            graph.edges.append(CodeEdge(
                                source_name=class_name,
                                target_name=child.text.decode("utf8"),
                                relationship="IMPLEMENTS"
                            ))
                
                # Recurse inside class
                body = node.child_by_field_name("body")
                if body:
                    for child in body.children:
                        self._traverse_python(child, graph, parent_name=class_name)
                        
        elif node.type == "function_definition":
            name_node = node.child_by_field_name("name")
            if name_node:
                func_name = name_node.text.decode("utf8")
                node_type = "method" if parent_name else "function"
                full_name = f"{parent_name}.{func_name}" if parent_name else func_name
                
                graph.nodes.append(CodeNode(
                    type=node_type,
                    name=full_name,
                    file_path=graph.file_path,
                    start_point=node.start_point,
                    end_point=node.end_point,
                ))
                if parent_name:
                    graph.edges.append(CodeEdge(
                        source_name=parent_name,
                        target_name=full_name,
                        relationship="CONTAINS"
                    ))
                    
                body = node.child_by_field_name("body")
                if body:
                    for child in body.children:
                        self._traverse_python(child, graph, parent_name=full_name)

        elif node.type == "call":
            # Heuristically register a CALLS edge
            func = node.child_by_field_name("function")
            if func and parent_name:
                called_name = func.text.decode("utf8")
                graph.edges.append(CodeEdge(
                    source_name=parent_name,
                    target_name=called_name,
                    relationship="CALLS"
                ))
                
        elif node.type in ("import_statement", "import_from_statement"):
            module_name = node.text.decode("utf8")
            graph.imports.append(module_name)
            
        else:
            for child in node.children:
                self._traverse_python(child, graph, parent_name)
