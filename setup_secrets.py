"""One-time setup: store the credentials this app needs in Databricks secrets.

Run locally with the Databricks CLI configured. Never commit a secret value.

    python setup_secrets.py

Re-runnable: creating a scope that already exists is not an error worth stopping
for, and put_secret overwrites, so this is safe to run again after rotating a
password.
"""
import getpass

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import ResourceAlreadyExists
from databricks.sdk.service import workspace

w = WorkspaceClient()

# ── Lakebase connection URL ──────────────────────────────────────────────────
# The scope name must match LAKEBASE_SECRET_SCOPE in app.yaml and the default in
# lakebase.py. Change it in one place and the app reads an empty scope.

try:
    w.secrets.create_scope(scope="weather-app-database")
except ResourceAlreadyExists:
    pass

w.secrets.put_secret(
    scope="weather-app-database",
    key="lakebase-url",
    string_value=getpass.getpass("Paste your Lakebase URL: "),
)

# Load-bearing. The scope's creator gets MANAGE and nobody else gets anything,
# so without this the deployed App's service principal cannot read a secret that
# is plainly visible to you in the workspace UI - it fails with 403 at runtime.
w.secrets.put_acl(
    scope="weather-app-database",
    principal="users",
    permission=workspace.AclPermission.READ,
)

print("stored weather-app-database/lakebase-url and granted READ to users")


# ── Placeholder: a second data source that needs an API key ──────────────────
#
# The retrieval endpoint already filters by `source_type`, and WEATHER_SOURCE_TYPES
# in app.yaml controls which values are accepted - so adding a source is a matter
# of harvesting it, not of changing the search code.
#
# NWS needs no key. A source that does (OpenWeatherMap, Tomorrow.io, a NOAA CPC
# scraper behind auth) gets its own scope, following the same shape day-2 uses for
# the Massive API. Uncomment and adjust:
#
# try:
#     w.secrets.create_scope(scope="weather-app-openweather")
# except ResourceAlreadyExists:
#     pass
#
# w.secrets.put_secret(
#     scope="weather-app-openweather",
#     key="api-key",
#     string_value=getpass.getpass("Paste your OpenWeatherMap API key: "),
# )
#
# w.secrets.put_acl(
#     scope="weather-app-openweather",
#     principal="users",
#     permission=workspace.AclPermission.READ,
# )
#
# print("stored weather-app-openweather/api-key and granted READ to users")
#
# Then, in the new client module (mirroring massive_client.py):
#
#     _SCOPE = os.environ.get("OPENWEATHER_SECRET_SCOPE", "weather-app-openweather")
#     _KEY = os.environ.get("OPENWEATHER_SECRET_KEY", "api-key")
#
#     def _get_api_key() -> str:
#         secret = _w.secrets.get_secret(scope=_SCOPE, key=_KEY)
#         return base64.b64decode(secret.value).decode("utf-8")
#
# ...and set the scope/key names in app.yaml so the deployed App can find them.
# A separate scope per source keeps the blast radius of a leaked key to one
# source, and lets you grant the App access to some sources but not others.
