"""One-time setup: store the Lakebase connection URL in a Databricks secret.

Run this locally with the Databricks CLI configured. Never commit the resulting
secret value anywhere.

    python setup_secrets.py
"""
import getpass

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import ResourceAlreadyExists
from databricks.sdk.service import workspace

SCOPE = "weather-app"
KEY = "lakebase-url"

w = WorkspaceClient()

# Re-runnable: creating a scope that already exists is not an error worth stopping for.
try:
    w.secrets.create_scope(scope=SCOPE)
except ResourceAlreadyExists:
    pass

w.secrets.put_secret(
    scope=SCOPE,
    key=KEY,
    string_value=getpass.getpass("Paste your Lakebase URL: "),
)

# Load-bearing. The scope's creator gets MANAGE and nobody else gets anything, so
# without this the deployed App's service principal cannot read a secret that is
# plainly visible in the workspace UI.
w.secrets.put_acl(
    scope=SCOPE,
    principal="users",
    permission=workspace.AclPermission.READ,
)

print(f"stored {SCOPE}/{KEY} and granted READ to users")
