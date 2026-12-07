from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import lancedb

from .indexer import DATABASE_PATH, TABLE_NAME


DISPLAY_COLUMNS = [
    "project",
    "document_type",
    "source_path",
    "heading_path",
    "chunk_number",
    "text",
    "content_hash",
]

app = FastAPI(title="BuildLoop LanceDB Viewer", docs_url=None, redoc_url=None)


@app.get("/", response_class=HTMLResponse)
def view_database() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>BuildLoop LanceDB Viewer</title>
  <style>
    body { font: 14px system-ui, sans-serif; margin: 24px; color: #202124; }
    h1 { font-size: 22px; }
    .toolbar { display: flex; gap: 12px; align-items: center; margin: 16px 0; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border: 1px solid #ddd; padding: 8px; text-align: left; vertical-align: top; }
    th { background: #f4f5f6; position: sticky; top: 0; }
    td.text { min-width: 360px; max-width: 720px; white-space: pre-wrap; overflow-wrap: anywhere; }
    td.path { min-width: 180px; }
    .table-wrap { overflow: auto; max-height: 78vh; }
    #status { color: #555; }
  </style>
</head>
<body>
  <h1>BuildLoop LanceDB Viewer</h1>
  <p>Read-only view of the local project chunks.</p>
  <div class="toolbar">
    <label for="project">Project</label>
    <select id="project"><option value="">All projects</option></select>
    <button id="refresh">Refresh</button>
    <span id="status" role="status"></span>
  </div>
  <div class="table-wrap">
    <table>
      <thead><tr>
        <th>Project</th><th>Type</th><th>Source path</th><th>Heading</th>
        <th>Chunk</th><th>Text</th>
      </tr></thead>
      <tbody id="rows"></tbody>
    </table>
  </div>
<script>
const fields = ["project", "document_type", "source_path", "heading_path", "chunk_number", "text"];
const projectSelect = document.getElementById("project");
const status = document.getElementById("status");

async function loadRows() {
  status.textContent = "Loading…";
  const params = new URLSearchParams();
  if (projectSelect.value) params.set("project", projectSelect.value);
  try {
    const response = await fetch("/api/rows?" + params.toString());
    if (!response.ok) throw new Error("Could not load LanceDB rows");
    const data = await response.json();
    const current = projectSelect.value;
    projectSelect.replaceChildren(new Option("All projects", ""));
    for (const project of data.projects) projectSelect.add(new Option(project, project));
    projectSelect.value = current;

    const body = document.getElementById("rows");
    body.replaceChildren();
    for (const row of data.rows) {
      const tr = document.createElement("tr");
      for (const field of fields) {
        const td = document.createElement("td");
        td.textContent = row[field] == null ? "" : String(row[field]);
        if (field === "text") td.className = "text";
        if (field === "source_path") td.className = "path";
        tr.appendChild(td);
      }
      body.appendChild(tr);
    }
    status.textContent = data.message || (data.rows.length + " chunks");
  } catch (error) {
    status.textContent = error.message;
  }
}

projectSelect.addEventListener("change", loadRows);
document.getElementById("refresh").addEventListener("click", loadRows);
loadRows();
</script>
</body>
</html>"""


@app.get("/api/rows")
def read_rows(project: str | None = None) -> dict:
    if not DATABASE_PATH.exists():
        return {"projects": [], "rows": [], "message": "Local database not found yet."}

    db = lancedb.connect(str(DATABASE_PATH))
    if TABLE_NAME not in db:
        return {"projects": [], "rows": [], "message": "No indexed table found yet."}

    table = db.open_table(TABLE_NAME)
    columns = [name for name in DISPLAY_COLUMNS if name in table.schema.names]
    rows = table.search().select(columns).to_list()
    projects = sorted({row["project"] for row in rows if row.get("project")})

    if project:
        rows = [row for row in rows if row.get("project") == project]

    return {"projects": projects, "rows": rows}
