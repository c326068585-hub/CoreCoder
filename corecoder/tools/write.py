"""File creation / overwrite."""

from pathlib import Path
from .base import ConcurrencyMode, Tool, filesystem_resource
from .edit import _changed_files


class WriteFileTool(Tool):
    name = "write_file"
    concurrency_mode = ConcurrencyMode.RESOURCE_WRITE
    description = (
        "Create a new file or completely overwrite an existing one. "
        "For small edits to existing files, prefer edit_file instead."
    )
    parameters = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path for the file",
            },
            "content": {
                "type": "string",
                "description": "Full file content to write",
            },
        },
        "required": ["file_path", "content"],
    }

    def resources_written(self, arguments: dict):
        return {filesystem_resource(str(self.resolve_path(arguments["file_path"])))}

    def execute(self, file_path: str, content: str) -> str:
        try:
            p = self.resolve_path(file_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)
            _changed_files.add(str(p))
            self.context.changed_files.add(str(p))
            n_lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
            return f"Wrote {n_lines} lines to {file_path}"
        except Exception as e:
            return f"Error: {e}"
