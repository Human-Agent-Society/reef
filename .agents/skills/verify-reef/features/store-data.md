# Store data

An owner uploads trajectories, tasks and artifacts to a namespace, which recipes and evaluations read.

## Sub-features

- `upload`: stores ATIF trajectories from JSON Lines
- `delete`: hides an item and keeps it among the deleted ones
- `restore`: brings the same content back

## How to get to it (user POV)

The routes below `/reef/namespaces/{owner}`.

## Driving it with instance.py

Preconditions: a new instance.

```bash
trajectory='{"schema_version": "ATIF-v1.6", "session_id": "t-1", "agent": {"name": "demo", "version": "1"},
  "steps": [{"step_id": 1, "source": "user", "message": "Hi"}, {"step_id": 2, "source": "agent", "message": "Hello"}]}'
call upload POST '/reef/namespaces/demo/data/trajectories?metadata=%7B%22kind%22%3A%22trajectory%22%7D' \
  "$(tr -d '\n' <<< "$trajectory")" -H 'content-type: application/x-ndjson' --expect 201
call stored GET /reef/namespaces/demo/data/t-1 --contains Hello
call delete DELETE /reef/namespaces/demo/data/t-1
call gone GET /reef/namespaces/demo/data/t-1 --expect 404 --contains item_not_found
call deleted-items GET /reef/namespaces/demo/deleted-items --contains '"id": "t-1"'
call restore POST /reef/namespaces/demo/deleted-items/restore '{"ids": ["t-1"]}'
call restored GET /reef/namespaces/demo/data/t-1 --contains Hello
```

## Gotchas

- Each line of the upload is one document, so a pretty-printed one fails.
- A trajectory with an image is refused unless the deployment trains on images.
