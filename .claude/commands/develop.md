---
description: Full-stack feature development for the Live Object Detection app. Runs the UI agent to design the frontend, the Implementation agent to code the backend, then the Test agent to write and run unit tests. Usage: /develop <feature description>
---

You are orchestrating a three-agent development workflow for the Live Object Detection Flask app.

The feature request is: **$ARGUMENTS**

Follow the steps below strictly in order. Do not skip steps or combine them.

---

## Step 1 — Analyse & Split

Before spawning any agent, read the current state of:
- `templates/index.html`
- `app.py`
- `tests/test_routes.py` (if it exists)
- `tests/test_detection.py` (if it exists)

Split the feature request into three clear work packages:

**UI package** (what the ui-agent will do):
- Which HTML elements to add or modify (include element IDs)
- Which CSS classes to add or modify
- Which existing API endpoints the new UI will call
- Any new JavaScript logic needed

**Backend package** (what the implementation-agent will do):
- Which routes or functions to add or modify
- Request/response shape for any new API endpoint
- Changes to `_state`, `DEFAULT_PARAMS`, or detection logic
- Any new state keys with their type and default value

**Test package** (what the test-agent will do):
- Which new routes need route tests
- Which new functions need unit tests
- Which existing tests need updating
- Any edge cases worth covering (bad input, empty state, etc.)

State all three packages clearly in your response before proceeding.

---

## Step 2 — UI Agent: Design & Frontend

Spawn the **ui-agent** with a self-contained brief that includes:

1. The exact feature to implement (do not assume the agent has seen this conversation)
2. Which files to edit (`templates/index.html` and/or `static/style.css`)
3. Specific element IDs and CSS class names to add or change
4. Which API endpoint(s) the new UI elements will call and the exact request JSON shape
5. Design constraints: dark theme colours, existing component patterns to follow

Tell the ui-agent to read the relevant files before making any changes.

**Wait for the ui-agent to finish completely before moving to Step 3.**

---

## Step 3 — Implementation Agent: Backend Coding

Spawn the **implementation-agent** with a self-contained brief that includes:

1. The exact feature to implement (do not assume the agent has seen this conversation)
2. Which file to edit (`app.py`)
3. New or changed route URLs, HTTP methods, and JSON shapes (must match what ui-agent calls)
4. Any new `_state` keys needed (type, default value, where to clear them)
5. Any new `DEFAULT_PARAMS` entries needed
6. How the feature integrates with the detection pipeline
7. Threading and locking requirements

Tell the implementation-agent to read `app.py` before making any changes.

**Wait for the implementation-agent to finish completely before moving to Step 4.**

---

## Step 4 — Test Agent: Write & Run Unit Tests

Spawn the **test-agent** with a self-contained brief that includes:

1. A description of what was just implemented (do not assume the agent has seen this conversation)
2. The exact new route URLs, HTTP methods, and JSON shapes to test
3. The new or changed Python functions to test (with their signatures)
4. Any new `_state` keys to verify
5. Edge cases to cover: missing fields, wrong types, empty state, no active camera frame
6. The existing test files to read first (so it does not duplicate tests)

Tell the test-agent to:
- Read `app.py` and any existing test files before writing anything
- Create `tests/__init__.py` and `tests/conftest.py` if they do not exist
- Write tests in `tests/test_routes.py` (routes) and `tests/test_detection.py` (functions)
- Run `python -m pytest tests/ -v --tb=short` after writing and report the full output

**Wait for the test-agent to finish and return its pytest output before moving to Step 5.**

---

## Step 5 — Review Results & Fix

After all three agents complete:

### 5a. Check frontend–backend contract
Confirm there are no mismatches between:
- What the UI agent calls (endpoint URL, HTTP method, JSON field names)
- What the implementation agent exposed

If a mismatch is found, fix it directly with Edit — do not re-spawn an agent for a one-line fix.

### 5b. Evaluate test results
Read the pytest output the test-agent reported:

- **All tests pass** → proceed to Step 5c.
- **Tests fail due to a bug in the implementation** → fix the bug in `app.py` directly, then run:
  ```bash
  python -m pytest tests/ -v --tb=short
  ```
  and confirm tests pass before continuing.
- **Tests fail due to a wrong test** → fix the test directly, re-run, confirm pass.
- **Tests cannot run (import error, missing dependency)** → diagnose and fix the setup issue, then re-run.

### 5c. Summary report
Report to the user:

```
## What was built

### UI changes (ui-agent)
- [file]: [what changed]

### Backend changes (implementation-agent)
- [route or function]: [what changed]

### Tests added (test-agent)
- [test file]: [N tests added, all passing]

### Test results
PASSED: N   FAILED: 0

### Next step
Restart the server:  python app.py
```
