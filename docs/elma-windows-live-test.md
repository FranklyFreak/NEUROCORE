# Windows + Ollama live-test checklist for Elma integration

This checklist is for the first local desktop validation after pulling `feature/0.8.0-cognition`. CI does not replace a Windows/Ollama soak test.

## Before launch

- [ ] Keep a separate backup of the existing NEUROCORE data directory.
- [ ] Confirm Ollama is running and the intended local Chronicle model is available.
- [ ] Confirm the app starts with the existing Python environment and GUI dependencies.
- [ ] Confirm no cloud provider fallback is enabled.
- [ ] Confirm the app does not automatically enable Heartbeat on startup.

## Persona

- [ ] Open the cognition tab and inspect the editable Persona Profile.
- [ ] Change one harmless style sentence, save, then restart the app.
- [ ] Confirm the saved profile is loaded from `<data_dir>/personality.txt`.
- [ ] Confirm dialogue and cognition prompts use the profile.
- [ ] Confirm agent permissions and platform safety policy are unchanged.

## Workspace

- [ ] Select a dedicated test folder, not a drive root or the entire user profile.
- [ ] Confirm the selection persists after restart.
- [ ] Ask Chronicle to list and read a harmless text file inside the workspace.
- [ ] Ask Chronicle to create a new `.py` or `.md` file; confirm the UI requires approval.
- [ ] Attempt a path traversal request and confirm it is rejected.
- [ ] Confirm `.env`, key/certificate files, symlinks outside the root, `.git`, virtual environments and dependency directories are not exposed.
- [ ] Confirm no shell or code execution action is offered.

## Project backup

- [ ] Register a small disposable test project.
- [ ] Include a normal source file and known secret test files such as `.env`.
- [ ] Create a backup and confirm the explicit confirmation prompt appears.
- [ ] Verify the archive reports `verified` and contains a manifest with SHA-256 hashes.
- [ ] Confirm known secret files and generated dependency directories are excluded.
- [ ] Manually inspect ordinary configuration files for embedded tokens; name-based filters cannot identify every secret value.
- [ ] Modify a copy of an archive payload and confirm verification fails.
- [ ] Do not test restore: restore functionality is not implemented yet.

## Heartbeat and STOP

- [ ] Create a real plan with one harmless task creation step.
- [ ] Confirm the step explicitly in the plan UI.
- [ ] Enable the task-create permission only if the test requires autonomous execution.
- [ ] Enable Heartbeat with a short threshold (5–10 seconds) for this test.
- [ ] Wait without interacting; confirm at most one plan starts.
- [ ] Confirm the task appears in the real task service and the operation journal records the result.
- [ ] Interact with the UI during another bounded run; confirm the scheduler receives a stop request and Heartbeat waits for a new idle period.
- [ ] Press global STOP; confirm Heartbeat is disabled and no next step starts.
- [ ] Restart the app; confirm Heartbeat remains disabled.

## Acceptance

- [ ] Existing test suite passes on the supported Python version.
- [ ] No duplicate mission/plan execution occurs.
- [ ] Unknown/interrupted operations are reconciled, never blindly retried.
- [ ] No file access escapes the selected workspace.
- [ ] Backup verification succeeds for an untouched archive and fails for a modified archive.
- [ ] Save the test report, app logs and exact Ollama model tag.

A failed item blocks declaring the autonomous integration production-ready.
