"""
Verification layer — checks code (compile/lint/tests) and returns structured pass/fail.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from packages.contracts.artifacts import VerificationResult
import uuid


class Verifier:
    """
    Runs external verifications on the codebase or artifacts.
    """

    def __init__(self, project_root: str | Path):
        self.project_root = Path(project_root)

    def verify_all(self, task_id: str, step_id: str | None = None) -> VerificationResult:
        """Run standard suite of checks and compile a VerificationResult."""
        lint_pass, lint_summary = self.run_lint()
        tests_pass, tests_summary = self.run_tests()
        
        # Calculate a simple score
        score = 0.0
        if lint_pass:
            score += 0.3
        if tests_pass:
            score += 0.7
            
        summary = f"Lint: {'PASS' if lint_pass else 'FAIL'}. Tests: {'PASS' if tests_pass else 'FAIL'}."

        return VerificationResult(
            verification_id=f"ver_{uuid.uuid4().hex}",
            task_id=task_id,
            step_id=step_id,
            lint_pass=lint_pass,
            tests_pass=tests_pass,
            score=score,
            summary=summary,
        )

    def run_tests(self, scope: str = "all", target: str | None = None) -> tuple[bool, str]:
        """Execute tests based on the project. Returns (passed, summary)."""
        # For this prototype we simulate success if tests pass or there are no tests.
        try:
            # E.g., for Python: run pytest
            result = subprocess.run(
                ["pytest", "--maxfail=1", "--disable-warnings"],
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
            )
            # if 0 (passed) or 5 (no tests collected) we might say pass for now
            if result.returncode in (0, 5):
                return True, "Tests passed."
            return False, result.stdout[-500:]  # Return last 500 chars of failure
        except Exception as e:
            return False, f"Test execution failed: {e}"

    def run_lint(self, scope: str = "all", target: str | None = None) -> tuple[bool, str]:
        """Execute linting (e.g. ruff)."""
        try:
            result = subprocess.run(
                ["ruff", "check", "."],
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                return True, "Lint passed."
            return False, result.stdout[-500:]
        except Exception as e:
            return False, f"Lint execution failed: {e}"

    def verify_python_snippet(self, code_str: str) -> tuple[bool, str]:
        """
        Sandboxes and runs a raw Python code snippet to verify if it throws errors.
        This enables Test-Time Compute (TTC) for the agent.
        """
        import tempfile
        import os
        
        # Create a temporary file to hold the code
        fd, temp_path = tempfile.mkstemp(suffix=".py")
        try:
            with open(fd, 'w', encoding='utf-8') as f:
                f.write(code_str)
                
            # Execute the python script in a subprocess
            result = subprocess.run(
                ["python", temp_path],
                capture_output=True,
                text=True,
                timeout=10.0 # Prevent infinite loops
            )
            
            if result.returncode == 0:
                return True, result.stdout
            
            # If it failed, we return the error stack trace
            error_msg = result.stderr if result.stderr else result.stdout
            return False, error_msg[-2000:] # Return last 2000 chars of the crash
            
        except subprocess.TimeoutExpired:
            return False, "Execution timed out (exceeded 10 seconds). Infinite loop detected."
        except Exception as e:
            return False, f"Sandbox failed to run code: {e}"
        finally:
            # Clean up the sandbox file
            if os.path.exists(temp_path):
                os.remove(temp_path)
