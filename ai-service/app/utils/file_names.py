"""Check for file names that other cluster nodes report."""

import re

# Databases and models can arrive from any node, and their names become part of
# shell commands on other nodes and of local paths. A matching name is safe in a
# shell command and stays inside its folder.
# Use with fullmatch(), because "$" would also accept a trailing newline.
SAFE_FILE_NAME = re.compile(r"(?!\.\.?\Z)[A-Za-z0-9._][A-Za-z0-9._-]*")
