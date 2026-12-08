# Optional `features.json` Template (Multi-Day Feature Builds)

Use only when a project has >5 discrete deliverables; otherwise track progress directly in `STATE.md`. Never delete items or loosen checks without explicit user approval.

```json
{
  "project": "<name>",
  "smoke_command": "<fast command verifying baseline health>",
  "features": [
    {
      "id": "F01",
      "description": "Concrete observable capability",
      "depends_on": [],
      "verify_command": "<exact command>",
      "passes": false,
      "verified_commit": null
    }
  ]
}
```
