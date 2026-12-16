# Project Folder Starter

Copy this entire folder to a new sibling folder under `app/docs/projects/`, then rename it to a stable lowercase kebab-case project slug.

Before indexing:

1. Fill in [design-guidelines.md](design-guidelines.md) with the project's UI, interaction, and accessibility guidance. Fill in [project-conventions.md](project-conventions.md) with the project's coding, testing, and workflow conventions.
2. If either file is absent from your project folder, BuildLoop uses the corresponding generic default in `app/docs/`. Remove the starter copy for any guidance you want to inherit.
3. Fill in [Product requirements](references/requirements.md) with the project's goals, users, scope, and constraints.
4. Fill in [Project architecture](references/architecture.md) with the project's platforms, technology choices, components, integrations, and data storage. Record which decisions are existing, recommended, or undecided.
5. Replace the starter notes in both reference files with project facts. Remove a template from your project copy if you have no material for it yet.
6. Keep secrets and credentials out of all documents.

Project design guidelines and conventions override the matching shared defaults as whole files. To retain the shared baseline, start with a copy of the shared file and edit it.

BuildLoop indexes Markdown under `references/` in your project copy. Add other source material there and reindex the project after changing its documents. The `_template/` folder itself is excluded from indexing.
